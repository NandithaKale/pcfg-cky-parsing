"""Data loading, cleaning, splitting, and corpus statistics for WSJ treebank."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nltk
import pandas as pd
from nltk.tree import Tree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_NLTK_DATA = PROJECT_ROOT / "nltk_data"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42


def ensure_treebank() -> None:
    """Ensure the NLTK treebank corpus is available locally."""
    if LOCAL_NLTK_DATA.exists() and str(LOCAL_NLTK_DATA) not in nltk.data.path:
        nltk.data.path.insert(0, str(LOCAL_NLTK_DATA))
    try:
        nltk.data.find("corpora/treebank")
    except LookupError:
        LOCAL_NLTK_DATA.mkdir(parents=True, exist_ok=True)
        nltk.download("treebank", download_dir=str(LOCAL_NLTK_DATA), quiet=True)


def strip_label(label: str) -> str:
    """Strip Penn Treebank function tags and co-indexation numbers.

    Preserves bracket-like tags such as -LRB-, -RRB-, -NONE-.
    Examples:
        NP-SBJ-1 -> NP
        ADJP-PRD=1 -> ADJP
        -LRB- -> -LRB-
    """
    if label.startswith("-") and label.endswith("-"):
        return label
    base = re.split(r"[-=]", label, maxsplit=1)[0]
    return base if base else label


def clean_tree(tree: Tree) -> Optional[Tree]:
    """Remove -NONE- empty elements, prune empty subtrees, and strip function tags."""
    if isinstance(tree, str):
        return tree

    # Preterminal node
    if len(tree) == 1 and isinstance(tree[0], str):
        if tree.label() == "-NONE-":
            return None
        return Tree(strip_label(tree.label()), [tree[0]])

    cleaned_children: List[Tree] = []
    for child in tree:
        cleaned = clean_tree(child)
        if cleaned is not None:
            cleaned_children.append(cleaned)

    if not cleaned_children:
        return None

    return Tree(strip_label(tree.label()), cleaned_children)


def load_cleaned_treebank() -> List[Tree]:
    """Load the NLTK WSJ treebank sample and return all cleaned trees."""
    ensure_treebank()
    from nltk.corpus import treebank

    raw_trees = treebank.parsed_sents()
    cleaned: List[Tree] = []
    for t in raw_trees:
        ct = clean_tree(t)
        if ct is not None and len(ct.leaves()) > 0:
            cleaned.append(ct)
    return cleaned


def split_indices(
    num_sentences: int,
    seed: int = SEED,
    train_frac: float = 0.8,
    dev_frac: float = 0.1,
) -> Dict[str, List[int]]:
    """Create reproducible 80/10/10 train/dev/test index splits."""
    indices = list(range(num_sentences))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_train = int(train_frac * num_sentences)
    n_dev = int(dev_frac * num_sentences)
    return {
        "train": indices[:n_train],
        "dev": indices[n_train : n_train + n_dev],
        "test": indices[n_train + n_dev :],
    }


def _collect_corpus_counts(trees: List[Tree]) -> Dict[str, object]:
    lengths = [len(t.leaves()) for t in trees]
    tokens: List[str] = []
    pos_tags = set()
    nonterminals = set()

    for t in trees:
        for pos_word in t.pos():
            tokens.append(pos_word[0])
            pos_tags.add(pos_word[1])
        for st in t.subtrees():
            if st.height() > 2:
                nonterminals.add(st.label())

    return {
        "num_sentences": len(trees),
        "num_tokens": len(tokens),
        "avg_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "lengths": lengths,
        "tokens": tokens,
        "vocab": set(tokens),
        "pos_tags": pos_tags,
        "nonterminals": nonterminals,
    }


def prepare_data(
    results_dir: Path = RESULTS_DIR,
    seed: int = SEED,
) -> Tuple[List[Tree], List[Tree], List[Tree], Dict[str, List[int]]]:
    """Load, clean, split the WSJ treebank, and export split.json and data_stats.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    trees = load_cleaned_treebank()
    splits = split_indices(len(trees), seed=seed)

    split_path = results_dir / "split.json"
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "total_sentences": len(trees),
                "counts": {k: len(v) for k, v in splits.items()},
                "indices": splits,
            },
            f,
            indent=2,
        )

    train_trees = [trees[i] for i in splits["train"]]
    dev_trees = [trees[i] for i in splits["dev"]]
    test_trees = [trees[i] for i in splits["test"]]

    all_stats = _collect_corpus_counts(trees)
    train_stats = _collect_corpus_counts(train_trees)
    dev_stats = _collect_corpus_counts(dev_trees)
    test_stats = _collect_corpus_counts(test_trees)

    train_vocab = train_stats["vocab"]
    dev_oov_tokens = sum(1 for w in dev_stats["tokens"] if w not in train_vocab)
    test_oov_tokens = sum(1 for w in test_stats["tokens"] if w not in train_vocab)
    dev_oov_types = sum(1 for w in dev_stats["vocab"] if w not in train_vocab)
    test_oov_types = sum(1 for w in test_stats["vocab"] if w not in train_vocab)

    dev_token_oov_rate = 100.0 * dev_oov_tokens / dev_stats["num_tokens"]
    test_token_oov_rate = 100.0 * test_oov_tokens / test_stats["num_tokens"]
    dev_type_oov_rate = 100.0 * dev_oov_types / len(dev_stats["vocab"])
    test_type_oov_rate = 100.0 * test_oov_types / len(test_stats["vocab"])

    # Build length histogram (per length and binned summary)
    len_counter = Counter(all_stats["lengths"])
    hist_rows = [{"length": length, "count": len_counter[length]} for length in sorted(len_counter)]
    pd.DataFrame(hist_rows).to_csv(results_dir / "length_histogram.csv", index=False)

    bin_defs = [
        ("1-10", 1, 10),
        ("11-15", 11, 15),
        ("16-25", 16, 25),
        ("26-40", 26, 40),
        ("41+", 41, 10000),
    ]
    rows = [
        {"split": "all", "metric": "sentences", "value": all_stats["num_sentences"]},
        {"split": "all", "metric": "tokens", "value": all_stats["num_tokens"]},
        {"split": "all", "metric": "avg_sentence_length", "value": round(all_stats["avg_length"], 4)},
        {"split": "all", "metric": "min_sentence_length", "value": all_stats["min_length"]},
        {"split": "all", "metric": "max_sentence_length", "value": all_stats["max_length"]},
        {"split": "all", "metric": "unique_nonterminals", "value": len(all_stats["nonterminals"])},
        {"split": "all", "metric": "unique_pos_tags", "value": len(all_stats["pos_tags"])},
        {"split": "all", "metric": "vocabulary_size", "value": len(all_stats["vocab"])},
        {"split": "train", "metric": "sentences", "value": train_stats["num_sentences"]},
        {"split": "train", "metric": "tokens", "value": train_stats["num_tokens"]},
        {"split": "train", "metric": "avg_sentence_length", "value": round(train_stats["avg_length"], 4)},
        {"split": "train", "metric": "unique_nonterminals", "value": len(train_stats["nonterminals"])},
        {"split": "train", "metric": "unique_pos_tags", "value": len(train_stats["pos_tags"])},
        {"split": "train", "metric": "vocabulary_size", "value": len(train_vocab)},
        {"split": "dev", "metric": "sentences", "value": dev_stats["num_sentences"]},
        {"split": "dev", "metric": "tokens", "value": dev_stats["num_tokens"]},
        {"split": "dev", "metric": "avg_sentence_length", "value": round(dev_stats["avg_length"], 4)},
        {"split": "dev", "metric": "vocabulary_size", "value": len(dev_stats["vocab"])},
        {"split": "dev", "metric": "oov_token_rate_pct", "value": round(dev_token_oov_rate, 4)},
        {"split": "dev", "metric": "oov_type_rate_pct", "value": round(dev_type_oov_rate, 4)},
        {"split": "test", "metric": "sentences", "value": test_stats["num_sentences"]},
        {"split": "test", "metric": "tokens", "value": test_stats["num_tokens"]},
        {"split": "test", "metric": "avg_sentence_length", "value": round(test_stats["avg_length"], 4)},
        {"split": "test", "metric": "vocabulary_size", "value": len(test_stats["vocab"])},
        {"split": "test", "metric": "oov_token_rate_pct", "value": round(test_token_oov_rate, 4)},
        {"split": "test", "metric": "oov_type_rate_pct", "value": round(test_type_oov_rate, 4)},
    ]
    for bin_label, lo, hi in bin_defs:
        cnt = sum(1 for length in all_stats["lengths"] if lo <= length <= hi)
        rows.append({"split": "all", "metric": f"length_hist_{bin_label}", "value": cnt})

    pd.DataFrame(rows).to_csv(results_dir / "data_stats.csv", index=False)
    return train_trees, dev_trees, test_trees, splits


if __name__ == "__main__":
    train_t, dev_t, test_t, _ = prepare_data()
    print(f"Prepared train={len(train_t)}, dev={len(dev_t)}, test={len(test_t)}")
