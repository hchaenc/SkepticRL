"""Two independent continuations. Only the fixed final update is eligible for evaluation."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import load_file, save

from ..benchmark.store import digest, encode
from . import decision_data, decision_gpu, decision_model, decision_plan, lora, trainer
from .qwen_tokens import EOS

_INTERVAL = 8


def tiny_data():
    """Short synthetic calls, including a later optional check and a held-out dialogue."""

    def read(index):
        # The unshifted name begins at position 8 after a two-token context.
        name = [27706] if index % 2 else [1830, 37129]
        spans = [
            ([1, index + 2, 151657, 198, 4913, 606, 788, 330, *name, EOS], 2, 0),
            ([1, 2, 3, 1830, 37129, EOS], 3, 0),
            ([1, 2, 3, 4, EOS], 3, 1),
        ]
        return [
            {"input_ids": ids, "prompt_length": n, "loss": {"full": 1, "selective": required}}
            for ids, n, required in spans
        ]

    n = decision_plan.UPDATES
    return decision_data.DecisionData(
        groups=[{"epoch": 1, "update": i + 1, "indices": [i]} for i in range(n)],
        validation=[n],
        read=read,
        target_hash=digest(encode({n: digest(encode(read(n)))})),
        positions={i: (0, 8) for i in range(n)},
    )


def _tiny_model(config):
    model = lora.build_model({**config, "mode": "tiny", "revision": None})
    return model, {
        "runtime": {"torch": str(torch.__version__), "device": "cpu"},
        "random_adapter_sha256": digest(save(trainer._adapter(model))),
    }


def _update(model, optimizer, data, group, arm, config):
    """Measure losses on the *same* forwards used for differentiation, without another shift."""
    totals, decisions = [], []

    def observe(batch, nll):
        # Both arms have exactly one unpadded call per microbatch. token_losses
        # emits assistant NLLs starting at the first unmasked target, in label order.
        (row,) = batch
        totals.append(nll.sum(dtype=torch.float64))
        pos = row["decision_index"]
        if pos is not None:
            decisions.append(nll[pos - (len(row["labels"]) - len(nll))])

    result = lora.train_update(
        model, optimizer, data.examples(group, arm), config, group["update"], observe=observe
    )
    result.update(
        decision_count=len(decisions),
        decision_nll_sum=torch.stack(decisions).sum(dtype=torch.float64).item()
        if decisions
        else 0.0,
        unweighted_nll_sum=torch.stack(totals).sum().item(),
    )
    return result


def _check_update(row, group, data, arm, config):
    """Verify the denominator and reconstruct the reported objective from unweighted NLLs."""
    turns = [t for i in group["indices"] for t in data.read(i)]
    labels = sum(len(t["input_ids"]) - t["prompt_length"] for t in turns)
    tokens = sum(len(t["input_ids"]) for t in turns)
    count = sum(i in data.positions for i in group["indices"])
    extra = decision_plan.ARMS[arm] - 1
    mass = labels + extra * count
    branch, total = row["decision_nll_sum"], row["unweighted_nll_sum"]
    expected = {
        "update": group["update"],
        "turns": len(turns),
        "forward_tokens": tokens,
        "padded_tokens": tokens,
        "labels": labels,
        "decision_count": count,
        "weight_sum": mass,
    }
    if (
        any(row[k] != v for k, v in expected.items())
        or not math.isclose(row["lr"], lora.learning_rate(config, group["update"]), rel_tol=1e-12)
        or not (0 <= total < math.inf and 0 <= branch < math.inf)
        or (branch > total and not math.isclose(branch, total, rel_tol=1e-12))
        or (not count and branch != 0)
        or any(
            not math.isfinite(row[k]) or row[k] < 0
            for k in ("loss", "grad_norm", "train_seconds", "peak_allocated_bytes")
        )
        or not math.isclose(
            row["loss"], (total + extra * branch) / mass, rel_tol=1e-5, abs_tol=1e-10
        )
    ):
        raise ValueError("Update disagrees with the frozen schedule, weights or objective")


def _check_progress(progress, data, arm, config):
    updates = progress["updates"]
    if len(updates) > config["updates"]:
        raise ValueError("Unexpected continuation length")
    for row, group in zip(updates, data.groups[: len(updates)], strict=True):
        _check_update(row, group, data, arm, config)
    final = len(updates) == config["updates"]
    if len(progress["validation"]) != int(final):
        raise ValueError("Validation is report-only at the final update")
    if final:
        scores = progress["validation"][0]
        targets = {}
        counts = {"required": 0, "optional": 0}
        for index in data.validation:
            turns = data.read(index)
            targets[index] = digest(encode(turns))
            for turn in turns:
                key = "required" if turn["loss"]["selective"] else "optional"
                counts[key] += len(turn["input_ids"]) - turn["prompt_length"]
        all_tokens = sum(counts.values())
        subset_nll = math.fsum(scores["val_loss_" + k] * n for k, n in counts.items())
        if (
            scores["update"] != config["updates"]
            or scores["val_targets_sha256"] != data.target_hash
            or digest(encode(targets)) != data.target_hash
            or scores["val_tokens_all"] != all_tokens
            or any(scores["val_tokens_" + k] != n for k, n in counts.items())
            or any(
                not 0 <= scores["val_loss_" + k] < math.inf for k in ("all", "required", "optional")
            )
            or not math.isclose(scores["val_loss_all"] * all_tokens, subset_nll, rel_tol=1e-12)
        ):
            raise ValueError("Invalid final validation coverage or unweighted loss")


def _config(frozen, data, arm, proof, tiny):
    if not tiny:
        decision_model.check(frozen, proof)
    return {
        "schema": "decision-sft-run-v1",
        "mode": "tiny" if tiny else "continuation",
        "arm": arm,
        "weight": decision_plan.ARMS[arm],
        "plan_sha256": decision_plan.PLAN_SHA256,
        "schedule_sha256": digest(encode(data.groups)),
        "validation_sha256": data.target_hash,
        "parent": proof,
    }


def _identity(run):
    parent = run["parent"]
    return {
        "mode": run["mode"],
        "plan_sha256": run["plan_sha256"],
        "schedule_sha256": run["schedule_sha256"],
        "validation_sha256": run["validation_sha256"],
        "runtime": parent["runtime"],
        "initial_sha256": (
            parent["random_adapter_sha256"]
            if run["mode"] == "tiny"
            else parent["start"]["weights_sha256"]
        ),
    }


def _read_run(folder, frozen, data, arm, tiny):
    run = json.loads((folder / "config.json").read_bytes())
    expected = _config(frozen, data, arm, run["parent"], tiny)
    if encode(expected) != encode(run):
        raise ValueError("Run mode, plan or arm changed")
    if (folder.parent / "experiment.json").read_bytes() != encode(_identity(run)):
        raise ValueError("Continuation parent, schedule or runtime changed")
    return run


def _summary(run, folder, progress, config):
    rows = progress["updates"]
    final = folder / f"step-{config['updates']:06d}"
    files = json.loads((final / "manifest.json").read_bytes())["files"]
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "turns",
            "labels",
            "decision_count",
            "weight_sum",
            "forward_tokens",
            "train_seconds",
        )
    }
    return {
        "mode": run["mode"],
        "arm": run["arm"],
        "updates": len(rows),
        "initial_sha256": _identity(run)["initial_sha256"],
        "training": totals,
        "unweighted_loss": math.fsum(r["unweighted_nll_sum"] for r in rows) / totals["labels"],
        "decision_loss": math.fsum(r["decision_nll_sum"] for r in rows) / totals["decision_count"],
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
        "validation": progress["validation"][0],
        "adapter": f"{final.name}/adapter",
        "weights_sha256": files["adapter/adapter_model.safetensors"],
        "adapter_config_sha256": files["adapter/adapter_config.json"],
    }


def _verify_final(folder, run, frozen, data):
    config = frozen["training"]
    final = folder / f"step-{config['updates']:06d}"
    trainer._verify_checkpoint(final, digest(encode(run)))
    progress = json.loads((final / "progress.json").read_bytes())
    if len(progress["updates"]) != config["updates"]:
        raise ValueError("Incomplete final checkpoint")
    _check_progress(progress, data, run["arm"], config)
    result = _summary(run, folder, progress, config)
    # Compare tensor contents even when the safetensors file metadata differs.
    weights = load_file(str(final / "adapter" / "adapter_model.safetensors"))
    if not weights or any(
        v.dtype != torch.float32 or not torch.isfinite(v).all() for v in weights.values()
    ):
        raise ValueError("Invalid saved LoRA tensors")
    result["tensors_sha256"] = digest(save(weights))
    if run["mode"] == "tiny":
        initial = result["initial_sha256"]
    else:
        _, parent = decision_gpu.reference(decision_gpu.BUNDLE)
        initial = digest(save(load_file(str(parent / "adapter_model.safetensors"))))
    if result["tensors_sha256"] == initial:
        raise ValueError("No change from the starting LoRA tensors")
    return result


def _completed(folder, run, frozen, data):
    expected = _verify_final(folder, run, frozen, data)
    if (folder / "summary.json").read_bytes() != encode(expected) + b"\n":
        raise ValueError("Continuation summary mismatch")
    return expected


def check(root, frozen, data, *, tiny=False):
    """Verify saved parent proofs, final artifacts, update accounting and summaries on CPU."""
    results = {}
    for arm in decision_plan.ARMS:
        folder = root / ("tiny" if tiny else "continuation") / arm
        run = _read_run(folder, frozen, data, arm, tiny)
        results[arm] = _completed(folder, run, frozen, data)
    if len({r["tensors_sha256"] for r in results.values()}) != len(results):
        raise ValueError("Both continuation arms saved identical LoRA tensors")
    return results


def _start(folder, frozen, data, arm, proof, tiny, resume):
    current = _config(frozen, data, arm, proof, tiny)
    meta = folder.parent / "experiment.json"
    if resume:
        previous = _read_run(folder, frozen, data, arm, tiny)
        if _identity(previous) != _identity(current):
            raise ValueError("Cannot resume with a different starting adapter or runtime")
        return previous
    folder.parent.mkdir(parents=True, exist_ok=True)
    if meta.exists():
        if meta.read_bytes() != encode(_identity(current)):
            raise ValueError("Both arms must share their parent and runtime")
    else:
        with meta.open("xb") as f:
            f.write(encode(_identity(current)))
    folder.mkdir(mode=0o700)
    (folder / "config.json").write_bytes(encode(current))
    return current


def run(root, frozen, data, arm, *, tiny=False, resume=False):
    if arm not in decision_plan.ARMS or digest(encode(frozen)) != decision_plan.PLAN_SHA256:
        raise ValueError("Unknown arm or modified plan")
    config = frozen["training"]
    folder = root / ("tiny" if tiny else "continuation") / arm
    if folder.exists() != resume or folder.is_symlink():
        raise ValueError("Use resume only for an existing arm or a fresh output directory")
    if tiny:
        model, proof = _tiny_model(config)
    else:
        decision_data.audit(data, frozen)
        print("Checking Full 238 on the pinned training stack", flush=True)
        model, proof = decision_model.load(frozen)
        print(f"Full preflight passed · RMSE {proof['gate']['rmse']['full']:.5f}", flush=True)
    run_config = _start(folder, frozen, data, arm, proof, tiny, resume)
    if resume and (folder / "summary.json").exists():
        return _completed(folder, run_config, frozen, data)
    key = digest(encode(run_config))
    torch.manual_seed(config["seed"])
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
        weight_decay=config["weight_decay"],
    )
    progress = trainer._resume(folder, key, model, optimizer, not tiny)
    _check_progress(progress, data, arm, config)
    for group in data.groups[len(progress["updates"]) :]:
        step = group["update"]
        if not tiny:
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        row = _update(model, optimizer, data, group, arm, config)
        if not tiny:
            torch.cuda.synchronize()
        row["train_seconds"] = perf_counter() - start
        row["peak_allocated_bytes"] = 0 if tiny else torch.cuda.max_memory_allocated()
        _check_update(row, group, data, arm, config)
        progress["updates"].append(row)
        if step == config["updates"]:
            print("Final unweighted validation · report only", flush=True)
            scores = lora.validate(model, data, config["micro_batch_size"])
            progress["validation"].append({"update": step, **scores})
        if step % _INTERVAL == 0 or step == config["updates"]:
            trainer._checkpoint(
                folder / f"step-{step:06d}", key, model, optimizer, progress, not tiny
            )
        print(
            f"{arm} {step}/{config['updates']} loss={row['loss']:.6g} "
            f"decisions={row['decision_count']} weight={row['weight_sum']:.0f} "
            f"lr={row['lr']:.3g} grad={row['grad_norm']:.4g} {row['train_seconds']:.1f}s",
            flush=True,
        )
    result = _verify_final(folder, run_config, frozen, data)
    if digest(save(trainer._adapter(model))) != result["tensors_sha256"]:
        raise ValueError("Saved adapter differs from the live LoRA tensors")
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "summary.json"
        path.write_bytes(encode(result) + b"\n")
        path.replace(folder / "summary.json")
    return result
