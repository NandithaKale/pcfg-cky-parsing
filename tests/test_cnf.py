"""Unit tests for CNF conversion and exact lossless roundtrip on the training set."""

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnf import from_cnf, to_cnf, verify_cnf_invariants
from src.data import load_cleaned_treebank, split_indices


def test_cnf_roundtrip_full_training_set() -> None:
    trees = load_cleaned_treebank()
    splits = split_indices(len(trees), seed=42)
    train_trees = [trees[i] for i in splits["train"]]

    assert len(train_trees) > 3000

    for h in (math.inf, 2, 1, 0):
        for t in train_trees:
            cnf = to_cnf(t, h=h, v=1)
            assert verify_cnf_invariants(cnf), f"Non-CNF node for h={h}: {cnf}"
            restored = from_cnf(cnf)
            assert restored == t, f"Roundtrip failed for h={h}:\nORIG: {t}\nREST: {restored}"


def test_cnf_roundtrip_vertical_markov_v2() -> None:
    trees = load_cleaned_treebank()
    splits = split_indices(len(trees), seed=42)
    train_trees = [trees[i] for i in splits["train"]]

    for t in train_trees:
        cnf = to_cnf(t, h=math.inf, v=2)
        assert verify_cnf_invariants(cnf)
        restored = from_cnf(cnf)
        assert restored == t
