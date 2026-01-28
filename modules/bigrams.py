"""
This module contains small helpers to build raw bigram count matrices from a
sequence of character indices and to convert counts to log-space while avoiding
log(0) by flooring small counts.
"""

import numpy as np


def bigram_counts(indices):
    """Build a 27x27 bigram count matrix from a sequence of indices.

    The function expects `indices` to be an iterable of integer indices in the
    range [0, 26], where 26 typically represents the space character. It
    returns a NumPy array of shape (27, 27) where entry [i, j] counts how many
    times index `i` is followed by index `j` in the input sequence.

    Args:
        indices (iterable): Sequence or array of integer character indices.

    Returns:
        numpy.ndarray: 2-D array with bigram counts (shape (27, 27)).
    """
    bigram_counts = np.zeros((27, 27))
    if len(indices) < 2:
        return bigram_counts

    # Pair successive characters and accumulate counts
    a = indices[:-1]
    b = indices[1:]
    for ai, bi in zip(a, b):
        bigram_counts[int(ai), int(bi)] += 1

    return bigram_counts


def log_bigram_counts(bigram_counts, floor=1.0):
    """Return log-counts with a floor to avoid log(0).

    A copy of `bigram_counts` is made and any entry smaller than `floor` is
    replaced by `floor` before taking the natural logarithm. The default
    `floor=1.0` ensures that zero counts become log(1)=0, which is convenient
    when using counts as (unnormalized) log-probabilities.

    Args:
        bigram_counts (numpy.ndarray): 2-D array of counts.
        floor (float): Minimum value used before taking the log.

    Returns:
        numpy.ndarray: Logarithm of the floored counts (same shape).
    """
    # Work on a copy to avoid mutating the caller's array
    bigram_counts_copy = bigram_counts.copy()
    bigram_counts_copy[bigram_counts_copy < floor] = floor

    # Return the elementwise logarithm
    return np.log(bigram_counts_copy)
