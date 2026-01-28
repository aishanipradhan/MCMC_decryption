"""MCMC decryption.

Provides a simple Metropolis-style MCMC implementation used to search for a
permutation of the alphabet that maximizes the log-likelihood under a bigram
model. The module expects `indices` to be sequences of integer indices where
0..25 represent letters and 26 represents the space character.
"""

import numpy as np
from .permutation import apply_permutation, swap, identity_perm
# from line_profiler import profile


# @profile
def score_log_likelihood(indices, perm, log_bigram_counts):
    """Compute the log-likelihood of a candidate permutation.

    The score is the sum of log bigram entries for each adjacent pair in the
    text after applying `perm` to the input `indices`.

    Args:
        indices (array-like): Sequence of integer indices (0..26).
        perm (array-like): Permutation mapping for letters 0..25.
        log_bigram_counts (numpy.ndarray): 27x27 array of log-counts.

    Returns:
        float: Sum of log bigram values for adjacent pairs.
    """
    # Map the input indices through the candidate permutation first
    mapped = apply_permutation(perm, indices)

    a = mapped[:-1]
    b = mapped[1:]

    # using vectorization for speed
    total = log_bigram_counts[a, b].sum()
    return total


def mcmc_decrypt(indices, log_bigram, rng=None, iterations=50000, p=0.95):
    """Run Metropolis MCMC to search for a decryption permutation.

    The algorithm proposes new permutations by swapping two letters in the
    current permutation and accepts or rejects the proposal using a Metropolis
    acceptance probability that depends on the difference in log-likelihoods
    and a tuning parameter `p`.

    Args:
        indices (array-like): Encoded ciphertext as indices 0..26.
        log_bigram (numpy.ndarray): 27x27 array of log bigram counts.
        iterations (int): Number of MCMC iterations to perform.
        p (float): Temperature-like scaling factor applied to score diff.

    Returns:
        tuple: `(best_perm, best_score, score_history)` where:
            - `best_perm` is the permutation array with the
              highest observed score.
            - `best_score` is the corresponding score.
            - `score_history` is a list of scores for each iteration.
    """

    if rng is None:
        rng = np.random.default_rng()

    current_perm = identity_perm()
    current_score = score_log_likelihood(indices, current_perm, log_bigram)

    best_perm = current_perm.copy()
    best_score = current_score

    score_history = [current_score]

    for _ in range(iterations):
        # Propose a new permutation by swapping two letters
        candidate_perm = swap(current_perm, rng)
        candidate_score = score_log_likelihood(indices, candidate_perm,
                                               log_bigram)

        # Acceptance probability (Metropolis rule with scaling p)
        accept_prob = min(1.0, np.exp((candidate_score - current_score) * p))

        if rng.random() < accept_prob:
            current_perm = candidate_perm
            current_score = candidate_score

            # Track the best seen permutation
            if current_score > best_score:
                best_perm = current_perm.copy()
                best_score = current_score

        score_history.append(current_score)

    return best_perm, best_score, score_history
