"""Probabilistic CKY (Viterbi) chart parser implemented from scratch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from nltk.tree import Tree

from src.cnf import from_cnf
from src.grammar import PCFG

Backpointer = Tuple[object, ...]
Cell = Dict[str, Tuple[float, Backpointer]]
Chart = Dict[Tuple[int, int], Cell]


@dataclass
class ParseResult:
    """Container for CKY parse output, chart, and score."""

    cnf_tree: Optional[Tree]
    tree: Optional[Tree]
    log_prob: float
    chart: Chart
    best_root: Optional[str]


def _prune_cell(cell: Cell, beam_size: Optional[int]) -> Cell:
    if beam_size is None or len(cell) <= beam_size:
        return cell
    top_items = sorted(cell.items(), key=lambda kv: kv[1][0], reverse=True)[:beam_size]
    return dict(top_items)


def _reconstruct_tree(chart: Chart, i: int, j: int, symbol: str) -> Tree:
    _, bp = chart[(i, j)][symbol]
    kind = bp[0]
    if kind == "TERM":
        surface_word = str(bp[1])
        return Tree(symbol, [surface_word])
    _, split_k, left_sym, right_sym = bp
    left_tree = _reconstruct_tree(chart, i, int(split_k), str(left_sym))
    right_tree = _reconstruct_tree(chart, int(split_k), j, str(right_sym))
    return Tree(symbol, [left_tree, right_tree])


def format_chart(tokens: List[str], chart: Chart, max_items_per_cell: int = 4) -> str:
    """Format a filled CKY chart as readable text."""
    n = len(tokens)
    lines: List[str] = [f"Tokens ({n}): " + " ".join(f"[{i}:{w}]" for i, w in enumerate(tokens))]
    for length in range(1, n + 1):
        lines.append(f"\n--- Span length {length} ---")
        for i in range(n - length + 1):
            j = i + length
            cell = chart.get((i, j), {})
            if not cell:
                lines.append(f"  ({i},{j}) '{' '.join(tokens[i:j])}': <EMPTY>")
                continue
            sorted_entries = sorted(cell.items(), key=lambda kv: kv[1][0], reverse=True)
            shown = []
            for sym, (lp, bp) in sorted_entries[:max_items_per_cell]:
                if bp[0] == "TERM":
                    shown.append(f"{sym} ({lp:.3f} <- '{bp[1]}')")
                else:
                    _, k, b_sym, c_sym = bp
                    shown.append(f"{sym} ({lp:.3f} <- {b_sym}@{k} + {c_sym})")
            extra = f" ... (+{len(sorted_entries) - max_items_per_cell} more)" if len(sorted_entries) > max_items_per_cell else ""
            lines.append(f"  ({i},{j}) '{' '.join(tokens[i:j])}': " + "; ".join(shown) + extra)
    return "\n".join(lines)


def cky_parse(
    tokens: List[str],
    grammar: PCFG,
    beam_size: Optional[int] = None,
    un_cnf: bool = True,
    verbose: bool = False,
) -> Optional[ParseResult]:
    """Run Viterbi CKY on a tokenized sentence. Returns None if no valid parse exists."""
    n = len(tokens)
    if n == 0:
        return None

    chart: Chart = {}
    by_left = grammar.by_left

    # Base case: span length 1 (lexical rules)
    for i, token in enumerate(tokens):
        mapped = grammar.map_word(token)
        candidates = grammar.by_word.get(mapped)
        cell: Cell = {}
        if candidates:
            for lhs, lp in candidates:
                cell[lhs] = (lp, ("TERM", token))
        chart[(i, i + 1)] = _prune_cell(cell, beam_size)

    # Recursive CKY spans of length 2..n
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length
            cell: Cell = {}
            for split_k in range(i + 1, j):
                left_cell = chart[(i, split_k)]
                right_cell = chart[(split_k, j)]
                if not left_cell or not right_cell:
                    continue

                for b_sym, (lp_b, _) in left_cell.items():
                    right_map = by_left.get(b_sym)
                    if not right_map:
                        continue
                    # Iterate over the smaller key set for speed
                    if len(right_map) <= len(right_cell):
                        for c_sym, lhs_list in right_map.items():
                            r_entry = right_cell.get(c_sym)
                            if r_entry is None:
                                continue
                            base_lp = lp_b + r_entry[0]
                            for a_sym, rule_lp in lhs_list:
                                cand_lp = base_lp + rule_lp
                                prev = cell.get(a_sym)
                                if prev is None or cand_lp > prev[0]:
                                    cell[a_sym] = (cand_lp, ("BIN", split_k, b_sym, c_sym))
                    else:
                        for c_sym, (lp_c, _) in right_cell.items():
                            lhs_list = right_map.get(c_sym)
                            if lhs_list is None:
                                continue
                            base_lp = lp_b + lp_c
                            for a_sym, rule_lp in lhs_list:
                                cand_lp = base_lp + rule_lp
                                prev = cell.get(a_sym)
                                if prev is None or cand_lp > prev[0]:
                                    cell[a_sym] = (cand_lp, ("BIN", split_k, b_sym, c_sym))

            chart[(i, j)] = _prune_cell(cell, beam_size)

    top_cell = chart.get((0, n), {})
    best_root: Optional[str] = None
    best_total_lp = -math.inf
    for sym, (lp, _) in top_cell.items():
        start_lp = grammar.start_probs.get(sym)
        if start_lp is not None:
            total_lp = lp + start_lp
            if total_lp > best_total_lp:
                best_total_lp = total_lp
                best_root = sym

    if best_root is None:
        if verbose:
            print(format_chart(tokens, chart))
            print("NO PARSE FOUND")
        return None

    cnf_tree = _reconstruct_tree(chart, 0, n, best_root)
    restored = from_cnf(cnf_tree) if un_cnf else cnf_tree

    if verbose:
        print(format_chart(tokens, chart))
        print(f"\nBest Root: {best_root}, Total Log-Prob: {best_total_lp:.6f}")
        print(restored.pformat(margin=80))

    return ParseResult(
        cnf_tree=cnf_tree,
        tree=restored,
        log_prob=best_total_lp,
        chart=chart,
        best_root=best_root,
    )


def save_worked_example(
    tokens: List[str],
    grammar: PCFG,
    output_path: Path,
) -> Optional[ParseResult]:
    """Parse a short sentence and save the full worked CKY chart, tree, and log-prob."""
    res = cky_parse(tokens, grammar, beam_size=None, un_cnf=True, verbose=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "=== CKY WORKED EXAMPLE ===",
        "Sentence: " + " ".join(tokens),
        "",
    ]
    if res is None:
        lines.append("NO PARSE FOUND")
    else:
        lines.append(format_chart(tokens, res.chart, max_items_per_cell=6))
        lines.append("")
        lines.append(f"Best Root Symbol: {res.best_root}")
        lines.append(f"Total Log-Probability: {res.log_prob:.6f}")
        lines.append(f"Total Probability: {math.exp(res.log_prob):.6e}")
        lines.append("")
        lines.append("Reconstructed CNF Tree:")
        lines.append(res.cnf_tree.pformat(margin=80) if res.cnf_tree else "")
        lines.append("")
        lines.append("Un-binarized / Un-collapsed Penn Tree:")
        lines.append(res.tree.pformat(margin=80) if res.tree else "")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return res
