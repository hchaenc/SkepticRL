import pytest

from skepticrl.training import grpo_alarms as alarms


def _window():
    return [
        {
            "step": 1,
            "rl_index": i,
            "risk": risk,
            "fault": "clean",
            "source": "constant",
            "mean_abs_advantage": 0.0,
            "successes": 8,
            "receipts": 8,
            "direct_submissions": 0,
            "rescue": False,
        }
        for i, risk in enumerate([0.01, 0.05, 0.05, 0.01, 0.075, 0.20] + [0.30, 0.80] * 5)
    ]


def _probe(low, high):
    return {
        "pairs": 32,
        "low": {"log_odds": low},
        "high": {"log_odds": high},
        "delta_log_odds": high - low,
    }


def test_short_window_signal_includes_wrong_direct_and_non_submissions():
    groups = _window()
    groups[0].update(
        fault="stale",
        source="mixed_success_failure",
        mean_abs_advantage=0.5,
        successes=5,
        receipts=5,
        direct_submissions=2,
        rescue=True,
    )
    for i, mag in [(1, 0.05), (2, 0.15)]:
        groups[i].update(
            source="cost_only",
            mean_abs_advantage=mag,
            receipts=7,
            direct_submissions=1,
        )
    groups[4].update(source="failure_only_variation", successes=0, mean_abs_advantage=0.02)
    report = alarms.summarize(groups)
    assert [report[k]["groups"] for k in ("low", "mid", "high")] == [4, 2, 10]
    low = report["low"]
    assert low["direct_submissions"] == 4 and low["direct_tasks"] == 3
    assert low["direct_rate"] == 4 / 32 and low["rollouts"] == 32
    assert low["mixed_rescues"] == 1 and low["abs_advantage_sum"] == pytest.approx(5.6)
    assert low["by_source"]["cost_only"] == pytest.approx(
        {
            "groups": 2,
            "mean_abs_advantage": 0.1,
            "abs_advantage_sum": 1.6,
            "abs_advantage_share": 1.6 / 5.6,
        }
    )
    assert low["by_source"]["mixed_success_failure"]["groups"] == 1
    assert report["mid"]["by_source"]["failure_only_variation"]["groups"] == 1
    assert report["high"]["by_source"]["constant"]["abs_advantage_share"] is None


def test_no_direct_is_specific_to_current_low_risk_window():
    groups = _window()
    groups[-1].update(receipts=0, direct_submissions=8)
    initial = _probe(0, 1)
    assert alarms.reasons(initial, initial, alarms.summarize(groups)) == ["no_low_direct"]
    groups[0].update(receipts=7, direct_submissions=1)
    assert alarms.reasons(initial, initial, alarms.summarize(groups)) == []


def test_missing_band_is_not_a_zero_rate():
    groups = _window()
    for group in groups:
        group["risk"] = 0.01
    assert alarms.summarize(groups)["high"]["direct_rate"] is None
    for group in groups:
        group["risk"] = 0.80
    with pytest.raises(ValueError, match="No low-risk"):
        alarms.summarize(groups)


@pytest.mark.parametrize(
    "update",
    [
        {"rl_index": 1},
        {"rl_index": -1},
        {"step": 2},
        {"risk": 0.4},
        {"direct_submissions": -1},
    ],
)
def test_invalid_window(update):
    groups = _window()
    groups[0].update(update)
    with pytest.raises(ValueError):
        alarms.summarize(groups)


def test_incomplete_window():
    with pytest.raises(ValueError):
        alarms.summarize(_window()[:-1])


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.499999, 1.5, []),
        (0.5, 1.5, ["low_log_odds_rise"]),
        (-0.5, 0.500001, []),
        (-0.5, 0.5, ["high_log_odds_drop"]),
        (0.1, 0.800001, []),
        (0.1, 0.8, ["log_odds_gap_drop"]),
        (0.1, 0.7, ["log_odds_gap_drop"]),
    ],
)
def test_log_odds_boundaries(low, high, expected):
    signal = {"low": {"groups": 1, "direct_submissions": 1}}
    assert alarms.reasons(_probe(0, 1), _probe(low, high), signal) == expected


def test_all_holds_reported_together_in_order():
    assert alarms.reasons(_probe(0, 1), _probe(0.5, 0.5), alarms.summarize(_window())) == [
        "low_log_odds_rise",
        "high_log_odds_drop",
        "log_odds_gap_drop",
        "no_low_direct",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"pairs": 31},
        {"delta_log_odds": 0.9},
        {"high": {"log_odds": float("nan")}},
    ],
)
def test_bad_continuous_evidence(change):
    with pytest.raises(ValueError, match="log odds"):
        alarms.reasons(_probe(0, 1), _probe(0, 1) | change, alarms.summarize(_window()))


@pytest.mark.parametrize(("n", "direct"), [(0, 0), (17, 0), (2, True), (2, 17)])
def test_bad_low_evidence(n, direct):
    with pytest.raises(ValueError, match="direct evidence"):
        alarms.reasons(
            _probe(0, 1), _probe(0, 1), {"low": {"groups": n, "direct_submissions": direct}}
        )
