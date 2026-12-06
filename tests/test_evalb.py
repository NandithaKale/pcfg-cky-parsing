"""Unit tests for COLLINS.prm-style evalb implementation."""

import sys
from pathlib import Path

from nltk.tree import Tree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evalb import evaluate_corpus, score_sentence, strip_for_evalb


def test_strip_deletes_root_and_punctuation() -> None:
    t = Tree("TOP", [
        Tree("S", [
            Tree("NP", [Tree("DT", ["The"]), Tree("NN", ["cat"])]),
            Tree(",", [","]),
            Tree("VP", [Tree("VBZ", ["sleeps"])]),
            Tree(".", ["."]),
        ])
    ])
    stripped = strip_for_evalb(t)
    assert stripped is not None
    assert stripped.label() == "S"
    assert stripped.leaves() == ["The", "cat", "sleeps"]


def test_evalb_exact_and_crossing() -> None:
    gold = Tree("S", [
        Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["man"])]),
        Tree("VP", [
            Tree("VBD", ["saw"]),
            Tree("NP", [Tree("DT", ["a"]), Tree("NN", ["dog"])]),
        ]),
    ])
    res_exact = score_sentence(gold, gold)
    assert res_exact.parsed
    assert res_exact.matched == res_exact.gold_brackets == res_exact.pred_brackets
    assert res_exact.crossing == 0
    assert res_exact.exact_match

    # Crossing bracket: (0, 2) vs (1, 3)
    bad = Tree("S", [
        Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["man"]), Tree("VBD", ["saw"])]),
        Tree("NP", [Tree("DT", ["a"]), Tree("NN", ["dog"])]),
    ])
    res_bad = score_sentence(gold, bad)
    assert res_bad.crossing >= 1
    assert not res_bad.exact_match

    summary = evaluate_corpus([gold, gold], [gold, None], regime="test")
    assert summary.total_sentences == 2
    assert summary.parsed_sentences == 1
    assert summary.coverage == 50.0
    assert summary.f1 == 100.0
