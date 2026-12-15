"""CPU checks for the vLLM 0.33.0 probe contract, including swapped adapters."""

import argparse
import json
from dataclasses import replace

import pytest

from skepticrl.agents import adapter_probe, sft_eval, sft_service
from skepticrl.agents.batch import RunConfig
from skepticrl.benchmark.store import digest, encode
from skepticrl.models.base import BackendError
from skepticrl.models.vllm import VLLMBackend
from skepticrl.training import probe_reference

_URL = "http://127.0.0.1:8001/v1"


def _args(tmp_path):
    parser = argparse.ArgumentParser()
    adapter_probe.add_probe_command(parser.add_subparsers())
    return parser.parse_args(
        [
            "sft-probe",
            "--checkpoints",
            "train",
            "--launch",
            "launch.json",
            "--reference",
            str(tmp_path / "ref.json"),
            "--base-url",
            _URL,
            "--out",
            str(tmp_path / "proof.json"),
        ]
    )


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    args = _args(tmp_path)
    launch = {
        "plan": {"base": {}, "full": {"model": "f"}, "selective": {"model": "s"}},
        "launch_id": "f" * 24,
        "sha256": "c" * 64,
    }
    names = sft_service.names(launch["plan"], launch["launch_id"])
    configs = {
        arm: RunConfig(backend="vllm", model=alias, sft_launch=launch)
        for arm, alias in names.items()
    }
    monkeypatch.setattr(sft_eval, "evaluation_plan", lambda *a: (configs, {}))
    # Tiny substitutes for the fixed token sequences. Keep real reference validation.
    probes = [
        {
            "name": "one",
            "token_ids": [8, 20, 15],
            "positions": [2],
            "scores": {"base": [-1.1], "full": [-0.33], "selective": [-0.6]},
        },
        {
            "name": "two",
            "token_ids": [99, 5, 8],
            "positions": [1, 2],
            "scores": {"base": [-0.8, -0.2], "full": [-0.5, -0.1], "selective": [-0.7, -0.21]},
        },
    ]
    monkeypatch.setattr(probe_reference, "PROBES_SHA256", probe_reference._probe_hash(probes))
    runtime = {
        "torch": "2.8.0",
        "transformers": "4.57.3",
        "peft": "0.17.1",
        "gpu": "cpu",
        "cuda": "cpu",
    }
    ref = probe_reference._record(launch["plan"], probes, runtime)
    args.reference.write_bytes(encode(ref))
    calls = []
    mapping = {name: arm for arm, name in names.items()}

    def request(self, method, path, payload=None):
        calls.append((self.model, path))
        if method == "GET":
            assert path == "/models"
            return 200, encode({"data": [{"id": name} for name in names.values()]})
        assert method == "POST" and path == "/completions"
        data = json.loads(payload)
        assert data["model"] == self.model and data["stream"] is False
        assert data["return_token_ids"] is True and data["add_special_tokens"] is False
        assert data["prompt_logprobs"] == data["max_tokens"] == 1
        ids = data["prompt"]
        probe = next(p for p in probes if p["token_ids"] == ids)
        scores = probe["scores"][mapping[self.model]]
        probs = [None, {str(ids[1]): {"logprob": -0.1}}, {}]
        for index, value in zip(probe["positions"], scores, strict=True):
            probs[index] = {"101": {"logprob": -0.01}, str(ids[index]): {"logprob": value - 0.005}}
        choice = {"prompt_token_ids": ids, "prompt_logprobs": probs, "finish_reason": "length"}
        return 200, encode({"model": self.model, "choices": [choice]})

    monkeypatch.setattr(VLLMBackend, "_request", request)
    monkeypatch.setenv("SKEPTICRL_API_KEY", "not-a-live-credential")
    return args, configs, mapping, calls


def test_proof_checks_all_models_and_replays_with_a_single_arm(fixture, capsys):
    args, configs, _, calls = fixture
    adapter_probe.probe_command(args)
    assert len(calls) == 9
    public = json.loads(capsys.readouterr().out)
    assert "observed" not in public and "reference" not in public
    assert b"not-a-live-credential" not in args.out.read_bytes()
    assert _URL.encode() not in args.out.read_bytes()
    args.reference.unlink()
    result = adapter_probe.read_proof(args.out, {"selective": configs["selective"]}, _URL + "/")
    assert result == adapter_probe.read_proof(args.out, configs)
    assert public["sha256"] == result["sha256"]
    assert result["distances"]["full"]["rmse"]["full"] == pytest.approx(0.005)
    assert len(calls) == 9
    with pytest.raises(ValueError, match="endpoint"):
        adapter_probe.read_proof(args.out, configs, _URL + "/another")
    stale = {
        k: replace(v, sft_launch={**v.sft_launch, "sha256": "a" * 64}) for k, v in configs.items()
    }
    with pytest.raises(ValueError, match="launch"):
        adapter_probe.read_proof(args.out, stale)


@pytest.mark.parametrize("error", ["both_base", "swapped", "duplicated"])
def test_refuse_wrong_weights_even_when_all_aliases_match(fixture, error):
    args, configs, mapping, _ = fixture
    full, selective = configs["full"].model, configs["selective"].model
    mapping[full], mapping[selective] = {
        "both_base": ("base", "base"),
        "swapped": ("selective", "full"),
        "duplicated": ("full", "full"),
    }[error]
    with pytest.raises(ValueError, match="Probe mismatch"):
        adapter_probe.probe_command(args)
    assert not args.out.exists()


@pytest.mark.parametrize("alter", ["observed", "reference", "limits", "distances", "missing"])
def test_proof_rehash_does_not_bypass_checks(fixture, alter):
    args, configs, *_ = fixture
    adapter_probe.probe_command(args)
    data = json.loads(args.out.read_bytes())
    data.pop("sha256")
    if alter == "observed":
        data["observed"]["full"] = data["observed"]["selective"]
    elif alter == "missing":
        data["observed"].pop("base")
    elif alter == "reference":
        data["reference"]["probes"][0]["token_ids"][1] += 1
    elif alter == "limits":
        data["limits"]["rmse"] = 10
    else:
        data["distances"]["base"]["max_absolute"] = 0
    args.out.write_bytes(encode({**data, "sha256": digest(encode(data))}))
    with pytest.raises(ValueError):
        adapter_probe.read_proof(args.out, {"selective": configs["selective"]})


@pytest.mark.parametrize("label", ["tied", "low_margin", "high_error"])
def test_uncertain_or_divergent_signatures_block_a_proof(fixture, label):
    args, *_ = fixture
    probes = json.loads(args.reference.read_bytes())["probes"]
    observed = {
        arm: {p["name"]: p["scores"][arm][:] for p in probes}
        for arm in ("base", "full", "selective")
    }
    if label == "high_error":
        observed["base"]["one"] = [-2.0]  # Closest to Base but above absolute tolerance.
    else:
        for p in probes:
            full = p["scores"]["full"]
            p["scores"]["selective"] = (
                [v - 0.001 for v in full] if label == "tied" else [v - 0.3 for v in full]
            )
            if label == "low_margin":
                observed["full"][p["name"]] = [v - 0.14 for v in full]
    with pytest.raises(ValueError, match="ambiguous"):
        adapter_probe._distances(probes, observed)


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_token_ids": [4, 5]},
        {"prompt_logprobs": [None, {"9": {"logprob": -3}}]},
        {"prompt_logprobs": [None, {"5": {"logprob": True}}]},
        {"prompt_logprobs": [None, {"5": {"logprob": 0.5}}]},
        {"prompt_logprobs": [None]},
        {"finish_reason": "error"},
    ],
)
def test_vllm_response_must_match_probe_exactly(change):
    probe = {"positions": [1], "token_ids": [3, 5]}
    choice = {
        "prompt_token_ids": [3, 5],
        "prompt_logprobs": [None, {"5": {"logprob": -3}}],
        "finish_reason": "stop",
    }
    with pytest.raises(BackendError):
        adapter_probe._read_scores(
            encode({"model": "m", "choices": [{**choice, **change}]}), "m", probe
        )
