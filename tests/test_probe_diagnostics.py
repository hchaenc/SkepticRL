"""CPU-only negative controls for the separate launch diagnostic. No model weights."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from skepticrl.agents import adapter_probe, behavior_study, sft_service
from skepticrl.agents import probe_diagnostics as pd
from skepticrl.agents.batch import RunConfig
from skepticrl.benchmark.store import digest, encode
from skepticrl.models.base import BackendError
from skepticrl.models.vllm import VLLMBackend
from skepticrl.training import probe_reference

URL = "http://127.0.0.1:8000/v1"


@pytest.fixture
def live(tmp_path, monkeypatch):
    plan = {
        "base": {"model": sft_service.BASE, "revision": sft_service.PIN, "run_id": "sft-base-238"}
    }
    uid = "a" * 24
    root = tmp_path / f"adapters-{uid}"
    for a in sft_service.ARMS:
        (root / a).mkdir(parents=True)
        hashes = {}
        for f in sft_service.FILES:
            blob = encode([a, f])
            (root / a / f).write_bytes(blob)
            hashes[f"adapter/{f}"] = digest(blob)
        sha = digest(encode(hashes))
        plan[a] = {
            "model": f"sft-{a}-238-{sha}",
            "revision": sft_service.PIN,
            "run_id": f"sft-{a}-238-{sha[:16]}",
            "update": 238,
            "adapter_sha256": sha,
            **{key: hashes[f"adapter/{f}"] for f, key in sft_service.FILES.items()},
        }
    launch = sft_service.launch_record(
        plan,
        uid,
        root,
        {"gpu": "fixture", "vllm": "0.33.0", "torch": "2.14", "cuda": "13.0"},
        "/bin/python",
    )
    names = sft_service.names(plan, uid)
    cfg = {
        a: RunConfig(backend="vllm", model=name, sft_launch=launch, revision=sft_service.PIN)
        for a, name in names.items()
    }
    items = []
    for i in range(16):
        n = 3 if i == 0 else 2
        items.append(
            {
                "name": f"fixture-{i}",
                "token_ids": [i, *range(1, n + 1)],
                "positions": list(range(1, n + 1)),
                "scores": {a: [-0.5 - 4 * j] * n for j, a in enumerate(names)},
            }
        )
    monkeypatch.setattr(probe_reference, "PROBES_SHA256", probe_reference._probe_hash(items))
    runtime = dict.fromkeys(("torch", "transformers", "peft", "gpu", "cuda"), "fixture")
    ref = probe_reference._record(plan, items, runtime)
    route = {name: a for a, name in names.items()}
    calls = []
    inventory = list(route)

    def request(self, method, path, payload=None):
        if method == "GET":
            assert path == "/models"
            return 200, encode({"data": [{"id": k} for k in inventory]})
        assert path == "/completions"
        params = json.loads(payload)
        ids = params["prompt"]
        item = items[ids[0]]
        assert params == dict(adapter_probe._REQUEST, model=self.model, prompt=item["token_ids"])
        calls.append(self.model)
        values = item["scores"][route[self.model]]
        scores = [None] + [{str(k): {"logprob": v}} for k, v in zip(ids[1:], values, strict=True)]
        choice = {"prompt_token_ids": ids, "finish_reason": "length", "prompt_logprobs": scores}
        return 200, encode({"model": self.model, "choices": [choice]})

    monkeypatch.setenv("SKEPTICRL_API_KEY", "fixture-key")
    monkeypatch.setattr(VLLMBackend, "_request", request)
    return cfg, ref, route, inventory, calls


def test_live_and_offline(live, tmp_path):
    cfg, ref, _, _, calls = live
    saved = pd.measure_identity(cfg, ref, URL)
    assert saved["identity_ok"] and saved["numerical_ok"]
    assert len(calls) == 48 and len(saved["staged_sha256"]) == 4
    assert b"fixture-key" not in encode(saved)
    legacy = adapter_probe._distances(ref["probes"], saved["observed"])
    for a in cfg:
        assert legacy[a]["rmse"] == saved["distances"][a]["rmse"]
        assert legacy[a]["max_absolute"] == saved["distances"][a]["max_absolute"]
    saved = json.loads(encode(saved))
    path = tmp_path / "diagnostic.json"
    path.write_bytes(encode(saved))
    with pytest.raises(ValueError):
        adapter_probe.read_proof(path, cfg, URL)
    Path(cfg["base"].sft_launch["adapter_root"]).rename(tmp_path / "offline")
    assert pd.validate_identity(saved, cfg, ref) == saved
    assert len(calls) == 48
    with pytest.raises(ValueError, match="endpoint"):
        pd.validate_identity(saved, cfg, ref, URL + "-changed")


@pytest.mark.parametrize("label", ["swap", "duplicate", "base"])
def test_wrong_weights_with_valid_names(live, label):
    cfg, ref, route, _, _ = live
    route[cfg["selective"].model] = "base" if label == "base" else "full"
    if label == "swap":
        route[cfg["full"].model] = "selective"
    record = pd.measure_identity(cfg, ref, URL)
    assert not record["identity_ok"] and not record["distances"]["selective"]["identity_ok"]
    assert not pd.validate_identity(record, cfg, ref, URL)["identity_ok"]


@pytest.mark.parametrize("issue", ["missing", "duplicate", "extra", "stale", "after"])
def test_wrong_inventory(live, issue, monkeypatch):
    cfg, ref, _, inventory, calls = live
    if issue == "missing":
        inventory.pop()
    elif issue == "duplicate":
        inventory.append(inventory[0])
    elif issue == "extra":
        inventory.append("another")
    elif issue == "stale":
        inventory[0] = "stale"
    else:
        measure = adapter_probe._measure

        def changed(*args):
            data = measure(*args)
            inventory.append("unexpected")
            return data

        monkeypatch.setattr(adapter_probe, "_measure", changed)
    with pytest.raises(BackendError, match="aliases"):
        pd.measure_identity(cfg, ref, URL)
    assert len(calls) == (48 if issue == "after" else 0)


@pytest.mark.parametrize("arm", sft_service.ARMS)
@pytest.mark.parametrize("filename", sft_service.FILES)
def test_corrupt_stage(live, arm, filename):
    cfg, ref, _, _, calls = live
    path = Path(cfg["base"].sft_launch["adapter_root"]) / arm / filename
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        pd.measure_identity(cfg, ref, URL)
    assert not calls


@pytest.mark.parametrize("error", ["gap", "ratio", "peak", "rmse"])
def test_separate_criteria(live, error):
    cfg, ref, *_ = live
    observed = pd.measure_identity(cfg, ref, URL)["observed"]
    for p in ref["probes"]:
        row = observed["full"][p["name"]]
        if error in ("gap", "ratio"):
            delta = 0.005 if error == "gap" else 0.26
            p["scores"]["selective"] = [x - delta for x in row]
            observed["selective"][p["name"]] = p["scores"]["selective"][:]
            if error == "ratio":
                observed["full"][p["name"]] = [x - 0.12 for x in row]
        elif error == "rmse":
            observed["full"][p["name"]] = [x - 0.3 for x in row]
    if error == "peak":
        observed["full"]["fixture-0"][0] -= 1.1
    result = pd.analyze(ref["probes"], observed)
    assert result["identity_ok"] == (error in ("rmse", "peak"))
    assert result["numerical_ok"] == (error in ("gap", "ratio"))
    with pytest.raises(ValueError, match="ambiguous"):
        adapter_probe._distances(ref["probes"], observed)


@pytest.mark.parametrize(
    "error", ["scores", "position", "limits", "gate", "reference", "command", "staging", "alias"]
)
def test_changed_rehashed_report(live, error):
    cfg, ref, *_ = live
    record = pd.measure_identity(cfg, ref, URL)
    if error == "scores":
        record["observed"]["base"] = record["observed"]["full"]
    elif error == "position":
        record["observed"]["full"]["fixture-0"].pop()
    elif error == "limits":
        record["limits"]["rmse"] = 99
    elif error == "gate":
        record["identity_ok"] = False
    elif error == "reference":
        ref["probes"][0]["scores"]["base"][0] -= 1
    elif error == "command":
        cfg["base"].sft_launch["argv"][-1] = cfg["base"].sft_launch["argv"][-2]
    elif error == "staging":
        record["staged_sha256"].clear()
    elif error == "alias":
        cfg["selective"] = replace(cfg["selective"], model=cfg["full"].model)
    record.pop("sha256")
    record["sha256"] = digest(encode(record))
    with pytest.raises(ValueError):
        pd.validate_identity(record, cfg, ref, URL)


def test_failed_identity_saved_and_blocks_collection_and_replay(live, tmp_path, monkeypatch):
    cfg, ref, route, _, calls = live
    route[cfg["selective"].model] = "full"
    runtime = {"gpu": "fixture", "uuid": "GPU-1"}
    monkeypatch.setattr(behavior_study, "_check_gpu", lambda *_: None)
    for online in (True, False):
        with pytest.raises(ValueError, match="Identity failed"):
            behavior_study._identity(tmp_path, cfg, ref, online, runtime)
        assert not json.loads((tmp_path / "identity.json").read_bytes())["identity_ok"]
        assert not (tmp_path / "vllm.json").exists()
    assert len(calls) == 48


def test_numerical_drift_only_allows_diagnostics(live, tmp_path, monkeypatch):
    cfg, ref, *_ = live
    runtime = {"gpu": "fixture", "uuid": "GPU-1"}
    monkeypatch.setattr(behavior_study, "_check_gpu", lambda *_: None)
    original = adapter_probe._measure

    def measure(*args):
        data = original(*args)
        for scores in data["selective"].values():
            scores[0] -= 1.1
        return data

    monkeypatch.setattr(adapter_probe, "_measure", measure)
    record = behavior_study._identity(tmp_path, cfg, ref, True, runtime)
    assert record["identity_ok"] and not record["numerical_ok"]
    assert behavior_study._identity(tmp_path, cfg, ref, False, runtime) == record
    with pytest.raises(ValueError):
        adapter_probe.read_proof(tmp_path / "identity.json", cfg, URL)
