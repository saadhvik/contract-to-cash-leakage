import os
import pytest
from pathlib import Path
from c2c.config import load_scenario, get_credential, MissingCredentialError

def test_load_scenario_reads_base_yaml():
    cfg = load_scenario("conf/scenario/base.yaml")
    assert cfg.portfolio.master_agreements == 510
    assert cfg.portfolio.business_units == 6
    assert cfg.period.start == "2023-01-01"
    assert cfg.period.end == "2026-06-30"

def test_get_credential_missing_raises_actionable_error(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError) as exc:
        get_credential("FRED_API_KEY")
    msg = str(exc.value)
    assert "FRED_API_KEY" in msg
    assert ".env" in msg

def test_get_credential_present_returns_value(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key-123")
    assert get_credential("FRED_API_KEY") == "test-key-123"
