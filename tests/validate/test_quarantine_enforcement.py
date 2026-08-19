import ast
from pathlib import Path


def test_no_detection_module_imports_gold_leakage_event():
    """G13: static scan. This phase builds no detection package yet, so this
    test currently guards the whole src/c2c tree except the modules explicitly
    allowed to touch ground truth (inject/, generate/ledger.py's writer path,
    validate/ — which legitimately reads it for certification)."""
    allowed_dirs = {"inject", "validate"}
    allowed_files = {"generate/ledger.py"}  # writer only, not a detector
    src_root = Path("src/c2c")
    violations = []
    for py_file in src_root.rglob("*.py"):
        rel = py_file.relative_to(src_root)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else None
        if top_dir in allowed_dirs or str(rel).replace("\\", "/") in allowed_files:
            continue
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "gold_leakage_event":
                violations.append(str(rel))
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names]
                if any("gold_leakage_event" in n for n in names):
                    violations.append(str(rel))
    assert violations == [], f"Quarantine violated by: {violations}"
