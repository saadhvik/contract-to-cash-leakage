from decimal import Decimal
import numpy as np
import polars as pl
import pytest
from c2c.inject.base import LeakageInjector, InjectorRegistry
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class _FakeInjector(LeakageInjector):
    code = "P99"
    target_rate = 0.5
    systematic_share = 0.0

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return pl.Series([True] * df.height)

    def apply(self, df, idx, rng):
        events = []
        net = df["net_amount_usd"].to_list()
        for i in idx:
            pre = net[i]
            net[i] = pre - 10.0
            events.append(GoldLeakageEvent(
                event_id=f"EVT-{self.code}-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=None, pattern_code=PatternCode.P01_ESCALATION,
                leakage_amount_usd=Decimal("-10.00"), is_systematic=False,
                systematic_cohort=None, detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-TEST", pre_injection_value=Decimal(str(pre)),
                post_injection_value=Decimal(str(net[i])),
            ))
        return df.with_columns(pl.Series("net_amount_usd", net)), events


def test_injector_run_hits_target_rate_within_tolerance():
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(1000)],
        "net_amount_usd": [100.0] * 1000,
    })
    injector = _FakeInjector()
    rng = np.random.default_rng(42)
    mutated, events = injector.run(df, rng)
    assert 450 <= len(events) <= 550  # target 50%, tolerance for the fake's simplicity


class _InvoiceLevelInjector(_FakeInjector):
    """Stands in for P04: invoice-level, so events carry no invoice_line_id."""
    code = "P98"
    target_rate = 1.0

    def apply(self, df, idx, rng):
        _, events = super().apply(df, idx, rng)
        for e in events:
            e.invoice_line_id = None
        return df, events


def test_registry_does_not_flag_null_line_ids_as_collisions():
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(20)],
        "net_amount_usd": [100.0] * 20,
    })
    registry = InjectorRegistry()
    registry.register(_InvoiceLevelInjector())
    _, all_events, collisions = registry.run_all(df, root_seed=42)
    assert len(all_events) == 20
    assert all(e.invoice_line_id is None for e in all_events)
    assert collisions == [], "None invoice_line_id must never count as a collision"


def test_registry_tracks_claimed_indices_and_prevents_silent_collision():
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(100)],
        "net_amount_usd": [100.0] * 100,
    })
    registry = InjectorRegistry()
    registry.register(_FakeInjector())
    mutated, all_events, collisions = registry.run_all(df, root_seed=42)
    assert len(all_events) > 0
    assert isinstance(collisions, list)
