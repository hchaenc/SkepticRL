"""Plan disjoint SFT streams and fill a fixed mix of accepted demonstrations."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from random import Random

from ..benchmark import store
from ..benchmark.generator import Case
from .coverage import register_prefixes
from .dialogue import Demonstration
from .sampling import _case
from .screening import screen


@dataclass(frozen=True)
class Stream:
    lesson: str
    slots: int
    base: int
    calibrated: bool = False


# One block contains 20 accepted demonstrations. The three balanced streams
# start on triple boundaries. A stream owns its whole range, including rejects.
_CAPACITY = 240_000
STREAMS = {
    "standard_calibrated": Stream("standard", 10, 3_000_000, calibrated=True),
    "standard_balanced": Stream("standard", 4, 3_240_000),
    "verify": Stream("verify", 3, 3_480_000),
    "freshness": Stream("freshness", 3, 3_720_000),
}
BLOCK = sum(s.slots for s in STREAMS.values())
TARGET = 2_000


def quotas(size: int) -> dict[str, int]:
    """Count accepted examples, independently of each teacher's acceptance rate."""
    if type(size) is not int or size <= 0 or size % BLOCK:
        raise ValueError(f"Use a positive multiple of {BLOCK} for the mixed SFT target")
    result = {name: size // BLOCK * stream.slots for name, stream in STREAMS.items()}
    if max(result.values()) > _CAPACITY:
        raise ValueError("SFT target exceeds a stream's reserved indices")
    return result


def slots(size: int) -> Iterator[str]:
    """Shuffle roles in fixed-size blocks without changing any stream's local draws."""
    quotas(size)
    for i in range(size // BLOCK):
        block = [name for name, stream in STREAMS.items() for _ in range(stream.slots)]
        Random(f"sft-mix-v1:{i}").shuffle(block)
        yield from block


def mix_case(name: str, index: int) -> Case:
    """A stream-local candidate index includes every attempted task, even failures."""
    if (
        not isinstance(name, str)
        or name not in STREAMS
        or type(index) is not int
        or not 0 <= index < _CAPACITY
    ):
        raise ValueError("Invalid mixed SFT stream or candidate index")
    stream = STREAMS[name]
    seed = stream.base + index
    # Absolute indices also separate the shuffles for prices, risks and ledger sizes.
    return _case("sft", seed, seed, calibrated=stream.calibrated)


def screened_mix(size: int) -> Iterator[tuple[dict, Demonstration]]:
    """Yield attempts in order. Only an eligible demonstration consumes a slot.

    Stream, teacher and task are fixed before acting. No fault, skill or choice of
    first action is used to select a replacement. A failed call disqualifies a chat.
    """
    targets = quotas(size)
    offsets = Counter()
    prefixes = {}
    for name in slots(size):
        while True:
            index = offsets[name]
            if index >= min(_CAPACITY, 4 * targets[name]):
                raise ValueError(f"Candidate reserve exhausted for {name} after {index} attempts")
            case = mix_case(name, index)
            offsets[name] += 1
            record = json.loads(store._audit([case]))
            row, demo = screen(index, record, STREAMS[name].lesson)
            clean_calls = all("error" not in step["observation"] for step in demo.trace)
            selected = row["admissible"] and clean_calls
            row.update(stream=name, clean_calls=clean_calls, selected=selected)
            if selected:
                register_prefixes(prefixes, demo)
            yield row, demo
            if selected:
                break
