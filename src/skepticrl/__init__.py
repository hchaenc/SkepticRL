"""SkepticRL: a sandbox for learning when to verify tool results."""

from .checks import make_triplet
from .env import OrdersEnv, make
from .policies import run_policy

__all__ = ["OrdersEnv", "make", "make_triplet", "run_policy"]
