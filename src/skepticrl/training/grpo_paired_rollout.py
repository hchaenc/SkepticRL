"""Two hidden worlds for a single calibrated Train task, sampled in one batch."""

from dataclasses import replace

from ..env import make
from ..scenario import Settings, sample_fault
from .grpo_paired_plan import PER_BRANCH
from .grpo_rollout import _collect_batch
from .grpo_short_audit import _prefix
from .sampling import plan_cases


def fault_for(cfg: Settings) -> str:
    """Condition only the private draw. Both environments retain the original risk."""
    return sample_fault(replace(cfg, failure_rate=1.0))


def collect_paired(index, tokenizer, sampler, *, seed=42):
    """Return clean then faulty episodes with independent per-branch advantages."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative sampling seed")
    case = plan_cases("rl", 1, offset=index)[0]
    cfg = Settings(**case.options)
    if case.track != "rl" or cfg.fault != "sample" or cfg.failure_rate != "train":
        raise ValueError("Expected a calibrated RL Train case")
    fault = fault_for(cfg)
    # Verify the decision point without adding any steps to the eight agent histories.
    if _prefix(case.options, "clean") != _prefix(case.options, fault):
        raise ValueError("The public decision history changed across hidden branches")
    envs, streams = [], []
    for branch, hidden in (("clean", "clean"), ("conditional_fault", fault)):
        for slot in range(PER_BRANCH):
            envs.append(make(**(case.options | {"fault": hidden})))
            streams.append(("grpo-paired-v1", seed, case.task_id, branch, slot))
    return _collect_batch(envs, streams, tokenizer, sampler, size=PER_BRANCH)
