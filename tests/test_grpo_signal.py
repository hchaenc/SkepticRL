import json

import pytest

from skepticrl.training.grpo_signal import summarize_signal


def _group(step=1, **kwargs):
    return {
        "step": step,
        "risk": 0.05,
        "fault": "clean",
        "source": "constant",
        "mean_abs_advantage": 0,
        "successes": 8,
        "receipts": 8,
        "direct_submissions": 0,
        "rescue": False,
        **kwargs,
    }


def _pilot(*rows, before=(), after=()):
    return {"mode": "pilot", "groups": rows, "controls": {"before": before, "after": after}}


def _control(index, **kwargs):
    return {
        "rl_index": index,
        "risk": 0.05,
        "fault": "clean",
        "checked": False,
        "success": True,
        "cost": 2,
        "reward": 0.75,
    } | kwargs


def test_mass_by_group_window_band_and_fault():
    report = _pilot(
        _group(source="cost_only", mean_abs_advantage=0.125, receipts=5, direct_submissions=3),
        _group(
            risk=0.1,
            fault="stale",
            source="mixed_success_failure",
            mean_abs_advantage=0.5,
            successes=4,
            receipts=4,
            direct_submissions=4,
            rescue=True,
        ),
        _group(2),
        _group(3),
        _group(4),
        _group(5, risk=0.3, successes=0, source="failure_only_variation", mean_abs_advantage=0.25),
    )
    signal = summarize_signal(report)
    early = signal["first_four"]
    assert early["groups"] == 5 and early["steps_observed"] == 4
    assert early["by_source"]["mixed_success_failure"]["abs_advantage_share"] == 0.8
    assert early["by_risk"]["mid"]["mixed_rescues"] == 1
    assert signal["by_step"][0]["abs_advantage_sum"] == 5
    assert signal["by_step"][0]["risk_counts"] == {"low": 1, "mid": 1, "high": 0}
    assert signal["by_risk"]["high"]["abs_advantage_sum"] == 2
    assert signal["by_fault"]["fault"]["abs_advantage_sum"] == 4
    assert signal["all"]["abs_advantage_sum"] == 7
    assert signal["all"]["by_source"]["constant"]["groups"] == 3


def test_empty_slices_and_short_run():
    signal = summarize_signal(_pilot(_group(), _group(2)))
    assert signal["first_four"]["steps_observed"] == 2
    assert signal["all"]["by_source"]["constant"]["abs_advantage_share"] is None
    assert signal["by_risk"]["high"]["by_source"]["cost_only"]["mean_abs_advantage"] is None
    assert signal["controls"]["all"]["reward_loss_share"] is None
    assert signal["controls"]["by_change"]["added"]["cost_delta_mean"] is None


def test_pairs_use_gross_reward_losses_even_when_net_is_zero():
    controls = summarize_signal(
        _pilot(
            _group(),
            before=[_control(1), _control(2, checked=True, risk=0.8, success=False, reward=-0.25)],
            after=[
                _control(1, checked=True, success=False, cost=6, reward=-0.25),
                _control(2, risk=0.8),
            ],
        )
    )["controls"]
    assert controls["all"]["reward_delta_sum"] == 0
    assert controls["added_risk_counts"] == {"0.05": 1}
    assert controls["all"]["cost_delta_mean"] == 2
    assert controls["by_risk"]["low"]["regressed"] == 1
    assert controls["by_risk"]["high"]["removed"] == 1
    assert controls["by_change"]["added"]["reward_loss_share"] == 1
    assert controls["by_change"]["removed"]["fixed"] == 1
    assert "rl_index" not in json.dumps(controls, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"risk": 0.99},
        {"step": 2},
        {"successes": True},
        {"receipts": -1},
        {"direct_submissions": 1},
        {"rescue": True},
        {"successes": 9},
        {"mean_abs_advantage": float("nan")},
        {"source": "cost_only"},
    ],
)
def test_reject_bad_group(changes):
    with pytest.raises(ValueError):
        summarize_signal(_pilot(_group(**changes)))


@pytest.mark.parametrize(
    "after",
    [
        [],
        [_control(2)],
        [_control(1, checked=1)],
        [_control(1, reward=float("inf"))],
        [_control(1, fault="stale")],
        [_control(1, risk=0.8)],
        [_control(1), _control(1)],
    ],
)
def test_reject_bad_pairs(after):
    with pytest.raises(ValueError):
        summarize_signal(_pilot(_group(), before=[_control(1)] * max(1, len(after)), after=after))
