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


def scenario_root_seed(scenario_cfg) -> int:
    """Root seed declared by a scenario config, falling back to the default.

    Clean-world generators (portfolio/terms/usage/legitimate) must honour
    `cfg.root_seed` the same way the injectors do; without this they silently
    ignored the scenario's seed and always drew from DEFAULT_ROOT_SEED.
    """
    seed = getattr(scenario_cfg, "root_seed", None) if scenario_cfg is not None else None
    return DEFAULT_ROOT_SEED if seed is None else int(seed)
