import numpy as np
from modules.bigrams import bigram_counts, log_bigram_counts


def test_bigram_counts_basic():
    indices = np.array([0, 1, 2, 1, 26])
    bc = bigram_counts(indices)
    assert bc.shape == (27, 27)
    assert bc[0, 1] == 1
    assert bc[1, 2] == 1
    assert bc[2, 1] == 1
    assert bc[1, 26] == 1


def test_log_bigram_counts_floor():
    counts = np.zeros((27, 27))
    counts[0, 0] = 3
    lg = log_bigram_counts(counts, floor=1.0)
    assert np.isfinite(lg).all()
    assert lg[0, 0] == np.log(3)
    assert lg[1, 1] == 0.0
