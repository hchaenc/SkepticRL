"""Shared Qwen evaluation settings. Training samplers can vary their temperature."""

REFERENCE_MODEL = "Qwen/Qwen3-32B"
PROTOCOL = "orders-agent-v2"
ENABLE_THINKING = False
TEMPERATURE = 0
MAX_TOKENS = 512
FORMAT_RETRIES = 2


def validate_format_retries(value: int) -> None:
    if type(value) is not int or not 0 <= value <= FORMAT_RETRIES:
        raise ValueError("format_retries must be 0, 1 or 2")
