import numpy as np
from c2c.generate.rng import child_rng

def test_same_name_same_seed_reproducible():
    a = child_rng("portfolio").integers(0, 1_000_000, size=10)
    b = child_rng("portfolio").integers(0, 1_000_000, size=10)
    assert np.array_equal(a, b)

def test_different_names_different_streams():
    a = child_rng("portfolio").integers(0, 1_000_000, size=10)
    b = child_rng("usage").integers(0, 1_000_000, size=10)
    assert not np.array_equal(a, b)

def test_adding_new_stream_does_not_shift_existing_stream():
    before = child_rng("terms").integers(0, 1_000_000, size=10)
    _ = child_rng("brand_new_stream_added_later").integers(0, 1_000_000, size=10)
    after = child_rng("terms").integers(0, 1_000_000, size=10)
    assert np.array_equal(before, after)

def test_different_root_seed_changes_stream():
    a = child_rng("portfolio", root_seed=1).integers(0, 1_000_000, size=10)
    b = child_rng("portfolio", root_seed=2).integers(0, 1_000_000, size=10)
    assert not np.array_equal(a, b)
