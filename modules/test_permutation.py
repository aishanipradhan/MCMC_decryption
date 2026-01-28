import numpy as np
from modules.permutation import (
    identity_perm, random_perm, swap, apply_permutation
    )


def test_identity():
    assert np.array_equal(identity_perm(), np.arange(26))


def test_random_perm_and_swap():
    rng = np.random.default_rng(0)
    perm = random_perm(rng)
    assert np.array_equal(np.sort(perm), np.arange(26))
    new = swap(perm, rng)
    diff = np.count_nonzero(new != perm)
    assert diff == 2


def test_apply_permutation_preserves_space():
    perm = identity_perm()
    indices = np.array([0, 1, 26, 25])
    out = apply_permutation(perm, indices)
    assert np.array_equal(out, indices)
