"""Own COLLINS.prm-style evalb implementation and PYEVALB cross-check."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from nltk.tree import Tree

from src.cnf import is_preterminal

PUNCT_TAGS = {"''", "``", ",", ".", ":"}
ROOT_LABELS = {"TOP", "ROOT", "S1"}


@dataclass
class SentenceEval:
    """Per-sentence evaluation counts."""

    parsed: bool
    length: int
    matched: int
    gold_brackets: int
    pred_brackets: int
    crossing: int
    exact_match: bool
    correct_tags: int
    num_tags: int


@dataclass
class EvalSummary:
    """Corpus-level evalb metrics."""

    regime: str
    total_sentences: int
    parsed_sentences: int
    coverage: float
    precision: float
    recall: float
    f1: float
    avg_crossing: float
    no_crossing_pct: float
    exact_match_pct: float
    tag_accuracy: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "regime": self.regime,
            "total_sentences": self.total_sentences,
            "parsed_sentences": self.parsed_sentences,
            "coverage": round(self.coverage, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "avg_crossing": round(self.avg_crossing, 4),
            "no_crossing_pct": round(self.no_crossing_pct, 4),
            "exact_match_pct": round(self.exact_match_pct, 4),
            "tag_accuracy": round(self.tag_accuracy, 4),
        }


def strip_for_evalb(tree: Tree) -> Optional[Tree]:
    """Apply COLLINS.prm preprocessing: delete TOP/ROOT and punctuation preterminals."""
    def _strip_punct(node: Tree) -> Optional[Tree]:
        if is_preterminal(node):
            if node.label() in PUNCT_TAGS:
                return None
            return Tree(node.label(), [node[0]])
        children: List[Tree] = []
        for c in node:
            if isinstance(c, Tree):
                sc = _strip_punct(c)
                if sc is not None:
                    children.append(sc)
        if not children:
            return None
        return Tree(node.label(), children)

    stripped = _strip_punct(tree)
    if stripped is None:
        return None
    while stripped.label() in ROOT_LABELS and len(stripped) == 1 and isinstance(stripped[0], Tree):
        stripped = stripped[0]
    return stripped


def extract_brackets_and_tags(
    tree: Tree,
) -> Tuple[List[Tuple[str, int, int]], List[Tuple[str, str]]]:
    """Extract non-preterminal brackets (label, start, end) and (word, pos) pairs."""
    brackets: List[Tuple[str, int, int]] = []
    pos_pairs: List[Tuple[str, str]] = []
    idx = 0

    def _walk(node: Tree) -> Tuple[int, int]:
        nonlocal idx
        if is_preterminal(node):
            start = idx
            idx += 1
            pos_pairs.append((node[0], node.label()))
            return start, idx

        child_spans = [_walk(c) for c in node if isinstance(c, Tree)]
        start = child_spans[0][0]
        end = child_spans[-1][1]
        if node.label() not in ROOT_LABELS:
            brackets.append((node.label(), start, end))
        return start, end

    _walk(tree)
    return brackets, pos_pairs


def score_sentence(gold_tree: Tree, pred_tree: Optional[Tree]) -> SentenceEval:
    """Score a single predicted tree against a gold tree under COLLINS.prm rules."""
    raw_len = len(gold_tree.leaves())
    if pred_tree is None:
        return SentenceEval(
            parsed=False,
            length=raw_len,
            matched=0,
            gold_brackets=0,
            pred_brackets=0,
            crossing=0,
            exact_match=False,
            correct_tags=0,
            num_tags=0,
        )

    gold_clean = strip_for_evalb(gold_tree)
    pred_clean = strip_for_evalb(pred_tree)
    if gold_clean is None or pred_clean is None:
        return SentenceEval(
            parsed=False,
            length=raw_len,
            matched=0,
            gold_brackets=0,
            pred_brackets=0,
            crossing=0,
            exact_match=False,
            correct_tags=0,
            num_tags=0,
        )

    gold_brackets, gold_tags = extract_brackets_and_tags(gold_clean)
    pred_brackets, pred_tags = extract_brackets_and_tags(pred_clean)

    gold_set = set(gold_brackets)
    pred_set = set(pred_brackets)
    matched = len(gold_set & pred_set)

    # Crossing brackets: predicted brackets not in gold_set whose span crosses any gold span
    gold_spans = [(s, e) for _, s, e in gold_brackets]
    crossing = 0
    for lbl, us, ue in pred_brackets:
        if (lbl, us, ue) in gold_set:
            continue
        for gs, ge in gold_spans:
            if (us < gs < ue < ge) or (gs < us < ge < ue):
                crossing += 1
                break

    correct_tags = sum(
        1 for (_, gp), (_, pp) in zip(gold_tags, pred_tags) if gp == pp
    )
    exact = matched == len(gold_brackets) and matched == len(pred_brackets)

    return SentenceEval(
        parsed=True,
        length=raw_len,
        matched=matched,
        gold_brackets=len(gold_brackets),
        pred_brackets=len(pred_brackets),
        crossing=crossing,
        exact_match=exact,
        correct_tags=correct_tags,
        num_tags=len(gold_tags),
    )


def summarize_evals(evals: List[SentenceEval], regime: str) -> EvalSummary:
    """Aggregate per-sentence evaluations into corpus-level evalb metrics."""
    total = len(evals)
    parsed = [e for e in evals if e.parsed]
    n_parsed = len(parsed)
    coverage = (100.0 * n_parsed / total) if total > 0 else 0.0

    if n_parsed == 0:
        return EvalSummary(
            regime=regime,
            total_sentences=total,
            parsed_sentences=0,
            coverage=coverage,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            avg_crossing=0.0,
            no_crossing_pct=0.0,
            exact_match_pct=0.0,
            tag_accuracy=0.0,
        )

    sum_matched = sum(e.matched for e in parsed)
    sum_gold = sum(e.gold_brackets for e in parsed)
    sum_pred = sum(e.pred_brackets for e in parsed)

    recall = (100.0 * sum_matched / sum_gold) if sum_gold > 0 else 0.0
    precision = (100.0 * sum_matched / sum_pred) if sum_pred > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    avg_crossing = sum(e.crossing for e in parsed) / n_parsed
    no_crossing_pct = 100.0 * sum(1 for e in parsed if e.crossing == 0) / n_parsed
    exact_match_pct = 100.0 * sum(1 for e in parsed if e.exact_match) / n_parsed

    sum_tags = sum(e.num_tags for e in parsed)
    sum_correct_tags = sum(e.correct_tags for e in parsed)
    tag_acc = (100.0 * sum_correct_tags / sum_tags) if sum_tags > 0 else 0.0

    return EvalSummary(
        regime=regime,
        total_sentences=total,
        parsed_sentences=n_parsed,
        coverage=coverage,
        precision=precision,
        recall=recall,
        f1=f1,
        avg_crossing=avg_crossing,
        no_crossing_pct=no_crossing_pct,
        exact_match_pct=exact_match_pct,
        tag_accuracy=tag_acc,
    )


def evaluate_corpus(
    gold_trees: Iterable[Tree],
    pred_trees: Iterable[Optional[Tree]],
    regime: str = "<=25",
) -> EvalSummary:
    """Evaluate a corpus of predicted trees against gold trees."""
    evals = [score_sentence(g, p) for g, p in zip(gold_trees, pred_trees)]
    return summarize_evals(evals, regime=regime)


def per_label_f1(
    gold_trees: Iterable[Tree],
    pred_trees: Iterable[Optional[Tree]],
    top_k: int = 10,
) -> List[Dict[str, object]]:
    """Compute precision, recall, F1 for the top-k most frequent gold constituent labels."""
    gold_counts: Counter[str] = Counter()
    pred_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()

    for g_tree, p_tree in zip(gold_trees, pred_trees):
        if p_tree is None:
            continue
        g_clean = strip_for_evalb(g_tree)
        p_clean = strip_for_evalb(p_tree)
        if g_clean is None or p_clean is None:
            continue
        g_br, _ = extract_brackets_and_tags(g_clean)
        p_br, _ = extract_brackets_and_tags(p_clean)

        g_set = set(g_br)
        p_set = set(p_br)
        for lbl, _, _ in g_br:
            gold_counts[lbl] += 1
        for lbl, _, _ in p_br:
            pred_counts[lbl] += 1
        for lbl, _, _ in (g_set & p_set):
            match_counts[lbl] += 1

    rows = []
    for lbl, g_cnt in gold_counts.most_common(top_k):
        p_cnt = pred_counts[lbl]
        m_cnt = match_counts[lbl]
        prec = (100.0 * m_cnt / p_cnt) if p_cnt > 0 else 0.0
        rec = (100.0 * m_cnt / g_cnt) if g_cnt > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "label": lbl,
                "gold_count": g_cnt,
                "pred_count": p_cnt,
                "matched": m_cnt,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    return rows


def _to_pyevalb_bracket_str(tree: Tree) -> str:
    """Format a stripped tree as a single-line bracket string safe for PYEVALB."""
    def _sanitize_word(w: str) -> str:
        # PYEVALB splits word_pos on '_' and treats '(' / ')' as bracket delimiters.
        return w.replace("_", "-").replace("(", "-LRB-").replace(")", "-RRB-")

    def _fmt(node: Tree) -> str:
        if is_preterminal(node):
            return f"({node.label()} {_sanitize_word(node[0])})"
        inner = " ".join(_fmt(c) for c in node if isinstance(c, Tree))
        return f"({node.label()} {inner})"

    return _fmt(tree)


def crosscheck_with_pyevalb(
    gold_trees: List[Tree],
    pred_trees: List[Optional[Tree]],
    output_path: Path,
) -> float:
    """Cross-check own evalb against PYEVALB on valid parsed sentences."""
    from PYEVALB import parser as pyevalb_parser
    from PYEVALB import scorer as pyevalb_scorer
    from PYEVALB import summary as pyevalb_summary

    valid_pairs = [(g, p) for g, p in zip(gold_trees, pred_trees) if p is not None]
    own_summary = evaluate_corpus(
        [g for g, _ in valid_pairs],
        [p for _, p in valid_pairs],
        regime="dev_parsed",
    )

    py_scorer = pyevalb_scorer.Scorer()
    py_results = []
    for idx, (g_tree, p_tree) in enumerate(valid_pairs):
        g_clean = strip_for_evalb(g_tree)
        p_clean = strip_for_evalb(p_tree)
        if g_clean is None or p_clean is None:
            continue
        g_str = _to_pyevalb_bracket_str(g_clean)
        p_str = _to_pyevalb_bracket_str(p_clean)
        g_py = pyevalb_parser.create_from_bracket_string(g_str)
        p_py = pyevalb_parser.create_from_bracket_string(p_str)
        res = py_scorer.score_trees(g_py, p_py)
        res.ID = idx
        py_results.append(res)

    py_sum = pyevalb_summary.summary(py_results)

    comparisons = [
        ("Precision (%)", own_summary.precision, py_sum.bracket_prec),
        ("Recall (%)", own_summary.recall, py_sum.bracket_recall),
        ("F1 (%)", own_summary.f1, py_sum.bracker_fmeasure),
        ("Exact Match (%)", own_summary.exact_match_pct, py_sum.complete_match),
        ("Average Crossing", own_summary.avg_crossing, py_sum.average_crossing),
        ("No Crossing (%)", own_summary.no_crossing_pct, py_sum.no_crossing),
        ("Tag Accuracy (%)", own_summary.tag_accuracy, py_sum.tagging_accuracy),
    ]

    max_diff = max(abs(a - b) for _, a, b in comparisons)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== EVALB CROSS-CHECK (Own Implementation vs PYEVALB) ===",
        f"Evaluated sentences (valid parses on dev <=25): {len(py_results)}",
        "",
        f"{'Metric':<20} {'Own evalb':>14} {'PYEVALB':>14} {'Abs Diff':>14}",
        "-" * 66,
    ]
    for name, own_v, py_v in comparisons:
        lines.append(f"{name:<20} {own_v:>14.6f} {py_v:>14.6f} {abs(own_v - py_v):>14.6e}")
    lines.append("-" * 66)
    lines.append(f"MAX ABSOLUTE DIFFERENCE: {max_diff:.6e}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return max_diff
