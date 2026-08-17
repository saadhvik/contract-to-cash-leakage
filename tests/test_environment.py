import importlib

def test_c2c_package_importable():
    mod = importlib.import_module("c2c")
    assert mod is not None

def test_core_dependencies_importable():
    import polars, duckdb, deltalake, pydantic, omegaconf  # noqa: F401
    import great_expectations, scipy, numpy, pandas, pyarrow  # noqa: F401
    import holidays, fredapi, dotenv  # noqa: F401
    from pydantic import __version__ as pydantic_version
    assert pydantic_version.startswith("2.")
