"""Maximum-likelihood PCFG induction from CNF trees with UNK signature classes."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd
from nltk.tree import Tree

from src.cnf import is_binarized_label, is_preterminal, to_cnf


def word_signature(word: str) -> str:
    """Map an unknown/rare word to a morphological/orthographic signature class."""
    if any(ch.isdigit() for ch in word):
        return "UNK-NUM"
    if "-" in word and not (word.startswith("-") and word.endswith("-")) and len(word) > 1:
        return "UNK-HYPHEN"
    if word and word[0].isupper():
        return "UNK-CAP"
    lw = word.lower()
    if lw.endswith("ing") and len(lw) > 4:
        return "UNK-ING"
    if lw.endswith("ed") and len(lw) > 3:
        return "UNK-ED"
    if lw.endswith("s") and len(lw) > 2 and not lw.endswith("ss"):
        return "UNK-S"
    return "UNK"


@dataclass
class PCFG:
    """Log-probability PCFG induced via maximum likelihood estimation."""

    binary_rules: Dict[str, Dict[Tuple[str, str], float]]
    lexical_rules: Dict[str, Dict[str, float]]
    start_probs: Dict[str, float]
    known_words: Set[str]
    binary_counts: Dict[Tuple[str, str, str], int]
    lexical_counts: Dict[Tuple[str, str], int]
    start_counts: Dict[str, int]
    lhs_counts: Dict[str, int]
    by_rhs: Dict[Tuple[str, str], List[Tuple[str, float]]]
    by_left: Dict[str, Dict[str, List[Tuple[str, float]]]]
    by_word: Dict[str, List[Tuple[str, float]]]
    unk_threshold: int = 2
    h: float = math.inf
    v: int = 1

    def map_word(self, word: str) -> str:
        """Map a surface token using the training vocabulary and UNK signature rules."""
        if word in self.known_words:
            return word
        sig = word_signature(word)
        if sig in self.by_word:
            return sig
        if "UNK" in self.by_word:
            return "UNK"
        return sig

    def verify_probabilities(self, tol: float = 1e-9) -> None:
        """Assert that start probabilities and every LHS rule distribution sum to 1."""
        start_sum = sum(math.exp(lp) for lp in self.start_probs.values())
        assert abs(start_sum - 1.0) < tol, f"Start probabilities sum to {start_sum}"

        all_lhs = set(self.binary_rules.keys()) | set(self.lexical_rules.keys())
        for lhs in all_lhs:
            total = 0.0
            if lhs in self.binary_rules:
                total += sum(math.exp(lp) for lp in self.binary_rules[lhs].values())
            if lhs in self.lexical_rules:
                total += sum(math.exp(lp) for lp in self.lexical_rules[lhs].values())
            assert abs(total - 1.0) < tol, f"LHS {lhs} probabilities sum to {total}"

    def stats_dict(self) -> Dict[str, int]:
        num_binary = sum(len(rhs_map) for rhs_map in self.binary_rules.values())
        num_lexical = sum(len(w_map) for w_map in self.lexical_rules.values())
        all_lhs = set(self.binary_rules.keys()) | set(self.lexical_rules.keys())
        binarized_nts = {nt for nt in all_lhs if is_binarized_label(nt)}
        return {
            "num_binary_rules": num_binary,
            "num_lexical_rules": num_lexical,
            "num_total_rules": num_binary + num_lexical,
            "num_nonterminals": len(all_lhs),
            "num_binarized_nonterminals": len(binarized_nts),
            "num_start_symbols": len(self.start_probs),
            "vocab_size_with_unk": len(self.by_word),
        }


def induce_pcfg(
    train_trees: Iterable[Tree],
    h: float = math.inf,
    v: int = 1,
    unk_threshold: int = 2,
    already_cnf: bool = False,
) -> PCFG:
    """Induce an MLE PCFG in CNF from training trees."""
    tree_list = list(train_trees)
    cnf_trees = tree_list if already_cnf else [to_cnf(t, h=h, v=v) for t in tree_list]

    word_freq: Counter[str] = Counter()
    for t in cnf_trees:
        word_freq.update(t.leaves())

    known_words = {w for w, c in word_freq.items() if c >= unk_threshold}

    binary_counts: Counter[Tuple[str, str, str]] = Counter()
    lexical_counts: Counter[Tuple[str, str]] = Counter()
    start_counts: Counter[str] = Counter()
    lhs_counts: Counter[str] = Counter()

    def _collect(node: Tree) -> None:
        if is_preterminal(node):
            lhs = node.label()
            raw_word = node[0]
            mapped = raw_word if raw_word in known_words else word_signature(raw_word)
            lexical_counts[(lhs, mapped)] += 1
            lhs_counts[lhs] += 1
            return
        if len(node) != 2:
            raise ValueError(f"Expected binary CNF node, got {node}")
        lhs = node.label()
        b_lbl = node[0].label()
        c_lbl = node[1].label()
        binary_counts[(lhs, b_lbl, c_lbl)] += 1
        lhs_counts[lhs] += 1
        _collect(node[0])
        _collect(node[1])

    for t in cnf_trees:
        start_counts[t.label()] += 1
        _collect(t)

    total_trees = sum(start_counts.values())
    start_probs = {
        sym: math.log(cnt / total_trees) for sym, cnt in start_counts.items()
    }

    binary_rules: Dict[str, Dict[Tuple[str, str], float]] = defaultdict(dict)
    by_rhs: Dict[Tuple[str, str], List[Tuple[str, float]]] = defaultdict(list)
    by_left: Dict[str, Dict[str, List[Tuple[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for (lhs, b_lbl, c_lbl), cnt in binary_counts.items():
        lp = math.log(cnt / lhs_counts[lhs])
        binary_rules[lhs][(b_lbl, c_lbl)] = lp
        by_rhs[(b_lbl, c_lbl)].append((lhs, lp))
        by_left[b_lbl][c_lbl].append((lhs, lp))

    for rhs_pair in by_rhs:
        by_rhs[rhs_pair].sort(key=lambda x: x[1], reverse=True)
    for b_lbl in by_left:
        for c_lbl in by_left[b_lbl]:
            by_left[b_lbl][c_lbl].sort(key=lambda x: x[1], reverse=True)

    lexical_rules: Dict[str, Dict[str, float]] = defaultdict(dict)
    by_word: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for (lhs, word), cnt in lexical_counts.items():
        lp = math.log(cnt / lhs_counts[lhs])
        lexical_rules[lhs][word] = lp
        by_word[word].append((lhs, lp))

    for word in by_word:
        by_word[word].sort(key=lambda x: x[1], reverse=True)

    grammar = PCFG(
        binary_rules=dict(binary_rules),
        lexical_rules=dict(lexical_rules),
        start_probs=start_probs,
        known_words=known_words,
        binary_counts=dict(binary_counts),
        lexical_counts=dict(lexical_counts),
        start_counts=dict(start_counts),
        lhs_counts=dict(lhs_counts),
        by_rhs=dict(by_rhs),
        by_left={b: dict(c_map) for b, c_map in by_left.items()},
        by_word=dict(by_word),
        unk_threshold=unk_threshold,
        h=h,
        v=v,
    )
    grammar.verify_probabilities()
    return grammar


def export_grammar_reports(grammar: PCFG, results_dir: Path) -> None:
    """Export grammar_stats.csv and top_rules.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stats = grammar.stats_dict()
    stats_rows = [{"metric": k, "value": v} for k, v in stats.items()]
    pd.DataFrame(stats_rows).to_csv(results_dir / "grammar_stats.csv", index=False)

    all_rules = []
    for (lhs, b_lbl, c_lbl), cnt in grammar.binary_counts.items():
        lp = grammar.binary_rules[lhs][(b_lbl, c_lbl)]
        all_rules.append(
            {
                "rule_type": "binary",
                "lhs": lhs,
                "rhs": f"{b_lbl} {c_lbl}",
                "count": cnt,
                "prob": math.exp(lp),
                "log_prob": lp,
            }
        )
    for (lhs, word), cnt in grammar.lexical_counts.items():
        lp = grammar.lexical_rules[lhs][word]
        all_rules.append(
            {
                "rule_type": "lexical",
                "lhs": lhs,
                "rhs": word,
                "count": cnt,
                "prob": math.exp(lp),
                "log_prob": lp,
            }
        )

    top_prob = sorted(
        all_rules, key=lambda r: (-r["prob"], -r["count"], r["lhs"], r["rhs"])
    )[:25]
    top_freq = sorted(
        all_rules, key=lambda r: (-r["count"], -r["prob"], r["lhs"], r["rhs"])
    )[:25]

    rows = []
    for rank, r in enumerate(top_prob, start=1):
        rows.append(
            {
                "category": "most_probable",
                "rank": rank,
                "rule_type": r["rule_type"],
                "lhs": r["lhs"],
                "rhs": r["rhs"],
                "count": r["count"],
                "prob": round(r["prob"], 6),
                "log_prob": round(r["log_prob"], 6),
            }
        )
    for rank, r in enumerate(top_freq, start=1):
        rows.append(
            {
                "category": "most_frequent",
                "rank": rank,
                "rule_type": r["rule_type"],
                "lhs": r["lhs"],
                "rhs": r["rhs"],
                "count": r["count"],
                "prob": round(r["prob"], 6),
                "log_prob": round(r["log_prob"], 6),
            }
        )
    pd.DataFrame(rows).to_csv(results_dir / "top_rules.csv", index=False)
