"""Primary page-size interventions on frozen Dev triplets."""

from dataclasses import replace
from functools import cache

from ..env import OrdersEnv
from ..scenario import Settings
from .generator import cases
from .store import encode, open_case

PAGE_SIZES = (50, 100, 150)
BILLING = ("per_page", "matched")


@cache
def _dev_triplets() -> frozenset[bytes]:
    return frozenset(
        encode(case)
        for small in (False, True)
        for case in cases("dev", small=small)
        if case.track == "paired"
    )


def page_env(case: dict, page_size: int, billing: str) -> OrdersEnv:
    """Keep a common budget large enough for the extra 50-row primary page."""
    if type(page_size) is not int or page_size not in PAGE_SIZES or billing not in BILLING:
        raise ValueError("Invalid pagination condition")
    fields = {key: case.get(key) for key in ("task_id", "group_id", "track", "options")}
    if encode(fields) not in _dev_triplets():
        raise ValueError("Pagination requires a frozen Dev triplet member")
    base = open_case(case)
    world = replace(base._world, budget=base._world.budget + 1)
    env = OrdersEnv(
        Settings(**{**case["options"], "budget": world.budget}),
        primary_page_size=page_size,
        free_primary_continuations=billing == "matched",
    )
    if env._world != world:
        raise ValueError("Pagination changed the underlying task")
    return env
