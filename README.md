# MCMC Decryption 

## Project Overview

This project implements a **Markov Chain Monte Carlo (MCMC)**–based approach to decrypting text encrypted with a simple substitution cipher.  
It demonstrates how probabilistic sampling and statistical scoring can be used to recover plaintext without knowing the encryption key in advance.
Classical substitution ciphers are easy to describe but hard to break using brute force due to the enormous key space.  
This project uses **MCMC sampling** to explore the space of possible decryptions and converge toward the most likely plaintext.

The algorithm iteratively proposes small changes to a candidate decryption, evaluates their likelihood, and accepts or rejects them according to MCMC rules.

---

## Repository Structure
```
.
├── driver.py                  # Main entry point for running decryption
├── modules/                   # Core MCMC decryption logic
│   ├── __init__.py            # Marks modules as a Python package
│   ├── preprocessing.py       # Text cleaning and normalization
│   ├── bigrams.py             # Bigram language model and scoring
│   ├── permutation.py         # Substitution key (permutation) handling
│   ├── decryption.py          # Applies permutation to decrypt text
│   ├── test_bigrams.py        # Tests for bigram scoring
│   ├── test_permutation.py    # Tests for permutation logic
│   ├── test_decryption.py     # Tests for decryption correctness
│   ├── test_preprocessing.py  # Tests for text preprocessing
├── some_text_encrypted.txt    # Example encrypted input text
├── wh.txt                     # Additional text data from *Wuthering Heights*
├── pyproject.toml             # Project configuration / metadata
└── README.md
```


## Modules Overview

The `modules/` directory contains the core logic for preprocessing text, scoring decryptions, and performing MCMC-based exploration of substitution keys.

### `preprocessing.py`
Handles all text preprocessing tasks prior to decryption.  
This includes cleaning raw input text, normalizing characters (e.g. converting to lowercase, removing punctuation), and formatting the text into a form suitable for statistical analysis and scoring.

---

### `bigrams.py`
Implements bigram-based language modeling and scoring.

This module:
- Computes bigram frequencies from reference text
- Assigns likelihood scores to decrypted text based on how closely its bigram distribution matches natural language
- Serves as the primary scoring mechanism used by the MCMC sampler to evaluate candidate decryptions

---

### `permutation.py`
Manages substitution cipher keys represented as permutations.

Includes:
- Creating and manipulating random substitution mappings
- Proposing small changes to an existing permutation (used by MCMC transitions)
- Ensuring valid one-to-one character mappings throughout the sampling process

---

### `decryption.py`
Contains the logic for applying a substitution key to encrypted text.

This module:
- Takes an encrypted string and a permutation key
- Produces the corresponding decrypted plaintext
- Acts as the bridge between proposed keys and scored plaintext output

---

### `test_bigrams.py`
Unit tests for the `bigrams.py` module.

Verifies:
- Correct computation of bigram frequencies
- Consistency and correctness of scoring behavior

---

### `test_permutation.py`
Unit tests for the `permutation.py` module.

Ensures:
- Validity of generated permutations
- Correct behavior of permutation proposals and transformations

---

### `test_decryption.py`
Unit tests for the `decryption.py` module.

Confirms:
- Accurate application of substitution keys
- Correct decryption output for known inputs

---

### `test_preprocessing.py`
Unit tests for the `preprocessing.py` module.

Validates:
- Proper text cleaning and normalization
- Expected preprocessing behavior on sample inputs

---

### `__init__.py`
Marks the directory as a Python package, allowing modules to be imported cleanly throughout the project.
