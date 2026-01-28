"""Text normalization and character/index conversion helpers.

This module provides small utilities used by the decryption project to
normalize raw text (lowercasing, removing non-letters, collapsing whitespace)
and to convert between characters and integer indices using the alphabet
`a`-`z` plus space.

Functions:
- :func:`preprocess_text` - normalize input strings
- :func:`text_to_indices` - map normalized text to numeric indices
- :func:`indices_to_text` - map numeric indices back to text
"""

import re
import string
import numpy as np

# Define the alphabet and mappings
all_chars = string.ascii_lowercase + " "
char_to_index_map = {c: i for i, c in enumerate(all_chars)}
index_to_char_map = {i: c for c, i in char_to_index_map.items()}


def preprocess_text(text):
    """
    Clean text by:
    - converting to lowercase
    - keeping only a-z and space
    - replacing line breaks with spaces
    - collapsing multiple spaces

    Returns a normalized string containing only the characters in ALPHABET.
    """
    text = text.lower()

    # replace newlines by space
    text = text.replace("\n", " ")

    # keep only letters + space
    text = re.sub(r"[^a-z ]", " ", text)

    # collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)

    # strip leading/trailing space
    return text.strip()


def text_to_indices(s):
    """
    Convert text string to array of indices based on char_to_index_map
    """
    s = preprocess_text(s)
    return np.array([char_to_index_map[c] for c in s])


def indices_to_text(arr):
    """
    Convert array of indices back to text string based on index_to_char_map
    """
    return ''.join(index_to_char_map[int(i)] for i in arr)
