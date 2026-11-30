import pytest

from docvqa.data import build_messages, doc_bucket
from docvqa.metrics import anls, anls_single, exact_match, levenshtein, nls, normalize


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("same", "same") == 0


def test_nls_bounds():
    assert nls("abc", "abc") == 1.0
    assert nls("", "") == 1.0
    assert nls("abc", "xyz") == 0.0


def test_anls_partial_credit_and_threshold():
    assert anls_single("$1,250", ["$1,250"]) == 1.0
    assert anls_single("1,25O", ["1,250"]) == pytest.approx(0.8)  # one OCR-style typo
    assert anls_single("completely wrong", ["42"]) == 0.0  # below threshold -> 0
    assert anls_single("Dec 3", ["December 3", "Dec 3"]) == 1.0  # best of multiple golds


def test_anls_is_case_insensitive():
    assert anls_single("ACME CORP", ["acme corp"]) == 1.0


def test_anls_average():
    assert anls(["a", "b"], [["a"], ["zzz"]]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        anls(["a"], [])


def test_exact_match_normalizes_punctuation():
    assert normalize("  Acme, Inc. ") == "acme inc"
    assert exact_match(["Acme Inc"], [["acme, inc."]]) == 1.0
    assert exact_match(["Acme"], [["acme inc"]]) == 0.0


def test_doc_split_is_deterministic_and_balanced():
    assert doc_bucket(123, 0.2) == doc_bucket(123, 0.2)
    share = sum(doc_bucket(i, 0.2) == "eval" for i in range(5000)) / 5000
    assert 0.17 < share < 0.23


def test_messages_shape():
    m = build_messages("What is the total?", "$40")
    assert m[0]["content"][0] == {"type": "image"}
    assert m[-1]["role"] == "assistant"
    assert len(build_messages("q")) == 1
