import numpy as np
from modules.decryption import (
    score_log_likelihood, mcmc_decrypt
    )
from modules.permutation import identity_perm
from modules.bigrams import bigram_counts, log_bigram_counts


def test_score_and_mcmc_basic():
    indices = np.array([0, 1, 2, 1, 26])
    bc = bigram_counts(indices)
    lg = log_bigram_counts(bc)
    perm = identity_perm()
    score = score_log_likelihood(indices, perm, lg)
    assert isinstance(score, float)

    best_perm, best_score, history = mcmc_decrypt(
        indices, lg, rng=np.random.default_rng(0), iterations=5, p=0.5
    )
    assert len(best_perm) == 26
    assert isinstance(best_score, float)
    assert isinstance(history, list)
    assert len(history) == 6
