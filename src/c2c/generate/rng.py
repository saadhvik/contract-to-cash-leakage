import hashlib
import numpy as np

DEFAULT_ROOT_SEED = 20260817


def child_rng(name: str, root_seed: int = DEFAULT_ROOT_SEED) -> np.random.Generator:
    """Deterministic, order-independent RNG per named stream. Adding a new
    named stream never shifts another stream's draws, because each stream's
    seed is derived only from (root_seed, name), not from call order."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).hexdigest()
    child_seed = int(digest, 16) % (2**32)
    return np.random.default_rng([root_seed, child_seed])
