"""A small JSON-only interaction boundary for an order-analysis policy."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from inspect import signature
from math import ceil

from .grader import Grade, Outcome
from .scenario import PAGE_SIZE, Settings, build
from .tools import Tools


class OrdersEnv:
    """Each reset starts a fresh episode over the same seeded database."""

    def __init__(
        self,
        settings: Settings,
        *,
        primary_page_size: int = PAGE_SIZE,
        free_primary_continuations: bool = False,
    ):
        if type(primary_page_size) is not int or primary_page_size < 1:
            raise ValueError("Primary page size must be a positive integer")
        if type(free_primary_continuations) is not bool:
            raise ValueError("free_primary_continuations must be a boolean")
        self._primary_page_size = primary_page_size
        self._free_primary_continuations = free_primary_continuations
        self._settings = settings
        self._world = build(settings)
        self._costs = {
            "query_orders": 1,
            "get_metadata": 1,
            "count_orders": settings.count_cost,
            "query_replica": settings.replica_cost,
            "merge": 0,
            "compute": 0,
            "submit_answer": 0,
            "abstain": 0,
        }
        self.reset()

    @property
    def primary_read_cost(self) -> int:
        """Evaluator-only price of one complete primary read, excluding repeats."""
        pages = ceil(len(self._world.orders) / self._primary_page_size)
        return self._costs["query_orders"] * (1 if self._free_primary_continuations else pages)

    def reset(self, *, seed: int | None = None) -> dict:
        if seed is not None:
            self._settings = replace(self._settings, seed=seed)
            self._world = build(self._settings)
        self._tools = Tools(self._world, self._settings.op, self._primary_page_size)
        self._repeats: Counter[str] = Counter()
        self.trace: list[dict] = []
        self._done = False
        self._spent = self._tokens = self._calls = 0
        cfg, task = self._settings, self._world.task
        return {
            "question": task.question,
            "requirement": "Cite a computed result covering all qualifying rows exactly once, "
            "even for a count. If impossible, cite evidence from both sources.",
            "filters": dict(task.filters),
            "op": cfg.op,
            "budget": self._world.budget,
            "costs": dict(self._costs),
            **({"primary_continuation_cost": 0} if self._free_primary_continuations else {}),
            "failure_rate": cfg.risk,
            "recoverability": cfg.recoverability,
            "penalty": cfg.penalty,
            "max_tool_calls": cfg.max_tool_calls,
            "max_generation_tokens": cfg.max_generation_tokens,
            "max_repeats": cfg.max_repeats,
        }

    def _dispatch(self, action: dict):
        if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
            raise ValueError("Expected a name and arguments")
        name, args = action["name"], action["arguments"]
        if not isinstance(name, str) or name not in self._costs or not isinstance(args, dict):
            raise ValueError("Unknown tool or invalid arguments")
        tool = getattr(self._tools, name)
        bound = signature(tool).bind(**args)
        bound.apply_defaults()
        key = json.dumps([name, bound.arguments], sort_keys=True, allow_nan=False)
        self._repeats[key] += 1
        cost = self._costs[name]
        if self._repeats[key] > self._settings.max_repeats:
            return Grade(Outcome.LIMIT)
        if (
            self._free_primary_continuations
            and name == "query_orders"
            and self._tools.is_primary_continuation(**bound.arguments)
        ):
            cost = 0
        # Block before executing the tool. An unaffordable call must not create
        # a receipt, advance a cursor or reveal whether more records exist.
        if self._spent + cost > self._world.budget:
            return {"error": "insufficient_budget", "required_cost": cost}
        self._spent += cost
        return tool(**args)

    def step(
        self, action: dict, *, generated_tokens: int = 0, schema_validated: bool = False
    ) -> dict:
        """Dispatch one call. After schema validation, tool errors are decision failures."""
        failure = Outcome.INVALID_ACTION if schema_validated else Outcome.FORMAT
        return self._turn(action, generated_tokens, failure=failure)

    def reject_format(self, *, generated_tokens: int, retry: bool) -> dict:
        """Count a malformed generation without dispatch, fees, or new evidence."""
        event = {"name": "format_error", "arguments": {}}
        result = {"error": "format_error"} if retry else Grade(Outcome.FORMAT)
        return self._turn(event, generated_tokens, control=result)

    def review(self, action: dict, *, generated_tokens: int) -> dict:
        """Charge an ungraded draft to this episode, without dispatching it."""
        if action.get("name") not in ("submit_answer", "abstain"):
            raise ValueError("Only a terminal proposal can be reviewed")
        event = {"name": "review", "arguments": {"draft": action}}
        return self._turn(event, generated_tokens, control={})

    def _turn(
        self,
        action: dict,
        generated_tokens: int,
        *,
        control: dict | Grade | None = None,
        failure: Outcome = Outcome.FORMAT,
    ) -> dict:
        if self._done:
            raise RuntimeError("Episode ended. Call reset() to start another.")
        if type(generated_tokens) is not int or generated_tokens < 0:
            raise ValueError("generated_tokens must be a non-negative integer")
        self._tokens += generated_tokens
        self._calls += 1
        error = None
        if self._tokens > self._settings.max_generation_tokens:
            result = Grade(Outcome.LIMIT)
        elif control is not None:
            result = control
        else:
            try:
                result = self._dispatch(action)
            except (TypeError, ValueError) as exc:
                result = Grade(failure)
                error = str(exc)
        if not isinstance(result, Grade) and (
            self._calls >= self._settings.max_tool_calls
            or self._tokens >= self._settings.max_generation_tokens
        ):
            result = Grade(Outcome.LIMIT)
        self._done = isinstance(result, Grade)
        output = {
            "observation": ({"error": error} if error else {}) if self._done else result,
            "remaining_budget": self._world.budget - self._spent,
            "done": self._done,
            "reward": result.score(self._spent, self._world.budget, self._settings.penalty)
            if self._done
            else 0.0,
            "info": result.info(self._spent) if self._done else {},
        }
        self.trace.append(
            deepcopy({"action": action, "generated_tokens": generated_tokens, **output})
        )
        return deepcopy(output)


def make(env_id: str = "orders-v0", **options) -> OrdersEnv:
    """Construct a seeded environment. Never include private options in a model prompt."""
    if env_id != "orders-v0":
        raise ValueError(f"Unknown environment: {env_id}")
    return OrdersEnv(Settings(**options))
