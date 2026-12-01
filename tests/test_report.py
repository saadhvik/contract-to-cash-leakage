from pathlib import Path
from c2c.report import render_certification_report


def test_render_certification_report_produces_self_contained_html(tmp_path):
    gate_results = {
        "provenance": {"cuad_contracts": 510, "cuad_license": "CC BY 4.0"},
        "fidelity": {
            "G7_benford": {"passed": True, "p_value": 0.42},
            "G8_escalation_ks": {"passed": True, "p_value": 0.31},
        },
        "ground_truth_summary": {"total_events": 9526, "total_dollars": 32_550_000.0},
        "detectability_ceiling": {"T1": 0.65, "T2": 0.28, "T3": 0.07, "max_recall": 0.93},
        "separability": {"roc_auc": 0.71, "top_features": [("net_amount_usd", 0.12)]},
        "reproducibility": {"passed": True, "mismatched_tables": [], "tables_compared": ["fct_invoice_line"]},
        "manifest": {"root_seed": 20260817, "code_hash": "abc123", "table_hashes": {"fct_invoice_line": "deadbeef"}},
    }
    out_path = tmp_path / "cert.html"
    render_certification_report(gate_results, out_path)
    content = out_path.read_text(encoding="utf-8")
    assert "<html" in content
    assert "0.93" in content  # detectability ceiling headline
    assert "<script src=" not in content  # self-contained: no external JS
    assert "<link rel=\"stylesheet\" href=\"http" not in content  # no external CSS


def test_render_certification_report_escapes_html_injection_in_gate_results(tmp_path):
    """Regression test: Verify HTML injection is escaped (not rendered as code)."""
    gate_results = {
        "provenance": {"cuad_contracts": 510, "cuad_license": "<script>alert(1)</script>"},
        "fidelity": {
            "G7_benford": {"passed": True, "p_value": 0.42},
            "G8_escalation_ks": {"passed": True, "p_value": 0.31},
        },
        "ground_truth_summary": {"total_events": 9526, "total_dollars": 32_550_000.0},
        "detectability_ceiling": {"T1": 0.65, "T2": 0.28, "T3": 0.07, "max_recall": 0.93},
        "separability": {"roc_auc": 0.71, "top_features": [("<img src=x onerror=alert(2)>", 0.12)]},
        "reproducibility": {"passed": True, "mismatched_tables": [], "tables_compared": ["fct_invoice_line"]},
        "manifest": {"root_seed": 20260817, "code_hash": "abc123", "table_hashes": {"fct_invoice_line": "deadbeef"}},
    }
    out_path = tmp_path / "cert.html"
    render_certification_report(gate_results, out_path)
    content = out_path.read_text(encoding="utf-8")

    # Verify dangerous payloads are escaped (not executable)
    assert "<script>alert(1)</script>" not in content  # literal unescaped script tag should NOT appear
    assert "&lt;script&gt;" in content  # escaped version should appear
    assert "<img src=x onerror=alert(2)>" not in content  # literal unescaped img tag should NOT appear
    assert "&lt;img src=x onerror=alert(2)&gt;" in content  # escaped version should appear
