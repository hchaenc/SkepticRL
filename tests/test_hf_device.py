"""Synthetic CUDA visibility checks. No GPU, model, or Torch installation required."""

import sys
from types import SimpleNamespace

import pytest

from skepticrl.models import hf_behavior as hf

_DEVICES = [f"GPU-0123abcd-0123-4567-89ab-{i:012x}" for i in range(4)]
_SELECTED = _DEVICES[2]


@pytest.fixture
def host(monkeypatch):
    host = SimpleNamespace(devices=_DEVICES, properties=SimpleNamespace(), count=1, bf16=True)

    def query(command, *, text, timeout):
        assert command == ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
        assert text and timeout == 15
        return "\n".join(host.devices) + "\n"

    def properties(index):
        assert index == 0
        return host.properties

    cuda = SimpleNamespace(
        device_count=lambda: host.count,
        is_bf16_supported=lambda: host.bf16,
        get_device_name=lambda index: "Synthetic GPU",
        get_device_properties=properties,
    )
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda=hf.STACK["cuda"]))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(hf, "version", hf.STACK.__getitem__)
    monkeypatch.setattr(hf.subprocess, "check_output", query)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return host


def test_serial_gpu(host):
    host.devices = [_SELECTED]
    assert hf._runtime() == {**hf.STACK, "gpu": "Synthetic GPU", "uuid": _SELECTED}
    host.devices = ["N/A"]
    with pytest.raises(ValueError, match="Missing GPU UUID"):
        hf._runtime()


@pytest.mark.parametrize("reported", [None, _SELECTED, _SELECTED[4:].upper()])
def test_uuid_worker(host, monkeypatch, reported):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _SELECTED)
    if reported is not None:
        host.properties.uuid = reported
    assert hf._runtime() == {**hf.STACK, "gpu": "Synthetic GPU", "uuid": _SELECTED}


@pytest.mark.parametrize(
    "mask", [None, "", "2", _SELECTED[:12], ",".join(_DEVICES[:2]), _SELECTED[:-1] + "9"]
)
def test_reject_ambiguous_or_unknown_mask(host, monkeypatch, mask):
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        hf._runtime()


@pytest.mark.parametrize(
    "devices",
    [[], _DEVICES[:3], [*_DEVICES[:3], _SELECTED], [*_DEVICES[:3], "GPU-partial"]],
)
def test_reject_invalid_inventory(host, monkeypatch, devices):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _SELECTED)
    host.devices = devices
    with pytest.raises(ValueError, match="four distinct full GPU UUIDs"):
        hf._runtime()


def test_reject_torch_uuid_mismatch(host, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _SELECTED)
    host.properties.uuid = _DEVICES[0]
    with pytest.raises(ValueError, match="cuda:0 UUID"):
        hf._runtime()


@pytest.mark.parametrize(("count", "bf16"), [(0, True), (2, True), (1, False)])
def test_require_one_visible_bf16_device(host, monkeypatch, count, bf16):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _SELECTED)
    host.count, host.bf16 = count, bf16
    with pytest.raises(ValueError, match="one visible BF16 CUDA GPU"):
        hf._runtime()


def test_require_frozen_stack(host, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _SELECTED)
    monkeypatch.setattr(hf, "version", lambda name: "0.0.0")
    with pytest.raises(ValueError, match="frozen reference software stack"):
        hf._runtime()
