"""Permutation helpers for mapping letter indices.

This module provides simple utilities for working with permutations of the
alphabet (letters `a`-`z`, indices 0..25). The space character is represented
by index 26 and is intentionally left unchanged by the permutation helpers.
"""

import numpy as np


def identity_perm():
    """Return the identity permutation over 26 letters.

    Returns a NumPy array containing [0, 1, ..., 25].
    """
    return np.arange(26)


def random_perm(rng):
    """Return a random permutartion of the 26 letters.

    The returned object is a NumPy array with a random ordering of integers
    0..25. This function uses in-place shuffling of an array and returns it.
    """
    perm = identity_perm()
    rng.shuffle(perm)
    return perm


def swap(perm, rng):
    """Return a new permutation formed by swapping two positions.

    Given an input permutation array `perm`, pick two distinct positions at
    random, swap their values, and return the new array. The original array
    is not modified.

    Args:
        perm (array-like): Length-26 permutation of integers 0..25.

    Returns:
        numpy.ndarray: A new permutation array with two entries swapped.
    """
    a, b = rng.choice(26, size=2, replace=False)
    new = perm.copy()
    new[a], new[b] = new[b], new[a]
    return new


def apply_permutation(perm, indices):
    """Apply a letter permutation to a sequence of indices.

    Letters (indices 0..25) are replaced by `perm[c]`. The space index (26)
    is left unchanged. The function returns a new array with the same shape as
    `indices`.

    Args:
        perm (array-like): Length-26 permutation mapping letters to letters.
        indices (array-like): Sequence of integer indices (0..26).

    Returns:
        numpy.ndarray: Transformed indices with the permutation applied.
    """
    out = np.empty_like(indices)
    for i, c in enumerate(indices):
        # Preserve the space character (index 26)
        if c == 26:
            out[i] = 26
        else:
            out[i] = perm[c]
    return out
