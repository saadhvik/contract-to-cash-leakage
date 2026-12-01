from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import polars as pl

from c2c.contracts.models import GoldLeakageEvent
from c2c.generate.rng import child_rng


class LeakageInjector(ABC):
    code: str
    target_rate: float
    systematic_share: float

    @abstractmethod
    def eligible(self, df: pl.DataFrame) -> pl.Series: ...

    @abstractmethod
    def apply(self, df: pl.DataFrame, idx: list[int], rng: np.random.Generator
               ) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]: ...

    def select(self, eligible_mask: pl.Series, n: int, rng: np.random.Generator) -> list[int]:
        candidates = [i for i, e in enumerate(eligible_mask.to_list()) if e]
        n = min(n, len(candidates))
        chosen = rng.choice(candidates, size=n, replace=False)
        return sorted(int(x) for x in chosen)

    def target_count(self, eligible_mask: pl.Series) -> int:
        """Number of rows to inject.

        The denominator is the ELIGIBLE population, not the whole table. The
        design spec states P03's rate as "% of SLA credit lines" and P04's as
        "% of invoices"; taking `target_rate * df.height` for those made the
        realized rate depend on how many unrelated rows happened to be present.
        Applying the eligible-population denominator uniformly is the sensible
        reading for all five patterns, so it is done in the base class.

        When a non-empty eligible population rounds to zero, one row is still
        injected -- otherwise a pattern silently contributes no ground truth at
        small scenario sizes.
        """
        population = int(eligible_mask.sum())
        if population == 0:
            return 0
        return max(1, int(round(self.target_rate * population)))

    def run(self, df: pl.DataFrame, rng: np.random.Generator
             ) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]:
        elig = self.eligible(df)
        idx = self.select(elig, self.target_count(elig), rng)
        return self.apply(df, idx, rng)


class InjectorRegistry:
    def __init__(self) -> None:
        self._injectors: list[LeakageInjector] = []

    def register(self, injector: LeakageInjector) -> None:
        self._injectors.append(injector)

    def run_all(self, df: pl.DataFrame, root_seed: int = 20260817
                 ) -> tuple[pl.DataFrame, list[GoldLeakageEvent], list[str]]:
        claimed: set[str] = set()
        all_events: list[GoldLeakageEvent] = []
        collisions: list[str] = []
        current = df
        for injector in self._injectors:
            rng = child_rng(f"inject_{injector.code}", root_seed=root_seed)
            current, events = injector.run(current, rng)
            for e in events:
                # Invoice-level patterns (P04) carry no invoice_line_id by
                # design; tracking None would make every event after the first
                # such one look like a collision with it.
                if e.invoice_line_id is None:
                    continue
                if e.invoice_line_id in claimed:
                    collisions.append(e.invoice_line_id)
                claimed.add(e.invoice_line_id)
            all_events.extend(events)
        return current, all_events, collisions
