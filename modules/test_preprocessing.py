import numpy as np
from modules.preprocessing import (
    preprocess_text, text_to_indices, indices_to_text
)


def test_preprocess_text():
    s = "Hello, WORLD!\nThis  is\tA test."
    out = preprocess_text(s)
    assert out == "hello world this is a test"


def test_text_indices_roundtrip():
    s = "Abc xyz"
    idx = text_to_indices(s)
    txt = indices_to_text(idx)
    assert txt == preprocess_text(s)
    assert isinstance(idx, np.ndarray)
    assert idx.dtype.kind in ("i",)
