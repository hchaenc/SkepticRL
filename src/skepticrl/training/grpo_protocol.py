"""Sampling contract shared by the Dev exploration diagnostic and future GRPO rollouts."""

from dataclasses import asdict, dataclass

from ..benchmark.store import digest, encode


@dataclass(frozen=True)
class SamplingProtocol:
    group_size: int = 8
    temperature: float = 0.7
    top_p: float = 1.0
    prompt: str = "standard"
    guidance: str = "pagination"
    tool_version: str = "clarified"
    enable_thinking: bool = False
    max_tokens: int = 512
    max_generation_tokens: int = 4096
    max_tool_calls: int = 20
    max_repeats: int = 3
    format_retries: int = 2
    penalty: float = 0.5

    @property
    def sha256(self):
        return digest(encode(asdict(self)))

    def check(self, cfg, settings):
        """Fail before inference if the frozen AB template or environment has drifted."""
        actual = {**settings, "prompt": cfg.prompt, "enable_thinking": cfg.enable_thinking}
        for key, value in asdict(self).items():
            if key not in ("group_size", "temperature", "top_p") and actual.get(key) != value:
                raise ValueError(f"GRPO sampling protocol mismatch for {key}")


GRPO = SamplingProtocol()
ROLLOUTS = GRPO.group_size
