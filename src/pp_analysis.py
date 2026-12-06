"""Deep PP attachment error analysis on parsed test trees."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from nltk.tree import Tree

from src.cnf import is_preterminal
from src.evalb import strip_for_evalb

TARGET_PREPS = ["of", "in", "for", "to", "with", "on", "at", "by", "from"]


@dataclass
class PPInstance:
    """Single PP occurrence with span, parent label, head preposition, and parent start."""

    span: Tuple[int, int]
    parent_label: str
    parent_start: int
    prep: str


def _extract_head_prep(pp_node: Tree) -> str:
    """Extract the lowercased head preposition inside a PP subtree."""
    for child in pp_node:
        if isinstance(child, Tree) and is_preterminal(child):
            if child.label() in {"IN", "TO", "RP", "RB"}:
                return child[0].lower()
    for pos_word in pp_node.pos():
        if pos_word[1] in {"IN", "TO"}:
            return pos_word[0].lower()
    leaves = pp_node.leaves()
    return leaves[0].lower() if leaves else ""


def _extract_pps(tree: Tree) -> List[PPInstance]:
    """Extract all PP nodes with their token span, parent label, parent start, and prep."""
    idx = 0
    node_spans: Dict[int, Tuple[int, int]] = {}

    def _assign_spans(node: Tree) -> Tuple[int, int]:
        nonlocal idx
        if is_preterminal(node):
            s = idx
            idx += 1
            node_spans[id(node)] = (s, idx)
            return s, idx
        child_spans = [_assign_spans(c) for c in node if isinstance(c, Tree)]
        span = (child_spans[0][0], child_spans[-1][1])
        node_spans[id(node)] = span
        return span

    _assign_spans(tree)

    instances: List[PPInstance] = []

    def _walk(parent: Tree) -> None:
        if is_preterminal(parent):
            return
        p_span = node_spans[id(parent)]
        for child in parent:
            if not isinstance(child, Tree):
                continue
            if child.label() == "PP":
                c_span = node_spans[id(child)]
                instances.append(
                    PPInstance(
                        span=c_span,
                        parent_label=parent.label(),
                        parent_start=p_span[0],
                        prep=_extract_head_prep(child),
                    )
                )
            _walk(child)

    _walk(tree)
    return instances


def _dist_bin(dist: int) -> str:
    if dist <= 2:
        return "1-2"
    if dist <= 5:
        return "3-5"
    if dist <= 10:
        return "6-10"
    return "11+"


def _pos_bin(pos: int) -> str:
    if pos <= 4:
        return "0-4"
    if pos <= 9:
        return "5-9"
    if pos <= 14:
        return "10-14"
    return "15-24"


def analyze_pp_attachment(
    gold_trees: List[Tree],
    pred_trees: List[Optional[Tree]],
    results_dir: Path,
) -> Dict[str, object]:
    """Run full PP attachment evaluation, breakdowns, and error dump."""
    results_dir.mkdir(parents=True, exist_ok=True)

    total_gold_pp = 0
    total_pred_pp = 0
    matched_pp_brackets = 0

    confusion = Counter()  # (gold_attach, pred_attach) for NP/VP
    unmatched_np_vp = 0
    other_attach_np_vp = 0

    prep_stats: Dict[str, Counter[str]] = defaultdict(Counter)
    dist_stats: Dict[str, Counter[str]] = defaultdict(Counter)
    pos_stats: Dict[str, Counter[str]] = defaultdict(Counter)

    error_examples: List[Dict[str, object]] = []
    correct_examples: List[Dict[str, object]] = []

    for sent_idx, (g_raw, p_raw) in enumerate(zip(gold_trees, pred_trees)):
        if p_raw is None:
            continue
        g_tree = strip_for_evalb(g_raw)
        p_tree = strip_for_evalb(p_raw)
        if g_tree is None or p_tree is None:
            continue

        g_pps = _extract_pps(g_tree)
        p_pps = _extract_pps(p_tree)

        g_span_set = {pp.span for pp in g_pps}
        p_span_set = {pp.span for pp in p_pps}
        total_gold_pp += len(g_pps)
        total_pred_pp += len(p_pps)
        matched_pp_brackets += len(g_span_set & p_span_set)

        p_by_span: Dict[Tuple[int, int], PPInstance] = {}
        for pp in p_pps:
            if pp.span not in p_by_span:
                p_by_span[pp.span] = pp

        tokens = g_tree.leaves()

        for g_pp in g_pps:
            if g_pp.parent_label not in {"NP", "VP"}:
                continue

            prep_key = g_pp.prep if g_pp.prep in TARGET_PREPS else "other"
            dist = max(0, g_pp.span[0] - g_pp.parent_start)
            d_bin = _dist_bin(dist)
            p_bin = _pos_bin(g_pp.span[0])

            prep_stats[prep_key]["gold_np_vp"] += 1
            if g_pp.parent_label == "NP":
                prep_stats[prep_key]["gold_np"] += 1

            p_pp = p_by_span.get(g_pp.span)
            if p_pp is None:
                unmatched_np_vp += 1
                continue
            if p_pp.parent_label not in {"NP", "VP"}:
                other_attach_np_vp += 1
                continue

            g_lbl = g_pp.parent_label
            p_lbl = p_pp.parent_label
            confusion[(g_lbl, p_lbl)] += 1

            prep_stats[prep_key]["matched"] += 1
            dist_stats[d_bin]["matched"] += 1
            pos_stats[p_bin]["matched"] += 1

            if g_lbl == p_lbl:
                prep_stats[prep_key]["correct"] += 1
                dist_stats[d_bin]["correct"] += 1
                pos_stats[p_bin]["correct"] += 1
                if len(correct_examples) < 6:
                    correct_examples.append(
                        {
                            "sent_idx": sent_idx,
                            "status": f"CORRECT ({g_lbl}->{p_lbl})",
                            "prep": g_pp.prep,
                            "pp_span": f"{g_pp.span} '{' '.join(tokens[g_pp.span[0]:g_pp.span[1]])}'",
                            "sentence": " ".join(g_raw.leaves()),
                            "gold_tree": g_raw.pformat(margin=10000),
                            "pred_tree": p_raw.pformat(margin=10000),
                        }
                    )
            else:
                err_type = f"{g_lbl}->{p_lbl}"
                if err_type == "NP->VP":
                    prep_stats[prep_key]["np_to_vp"] += 1
                    dist_stats[d_bin]["np_to_vp"] += 1
                    pos_stats[p_bin]["np_to_vp"] += 1
                else:
                    prep_stats[prep_key]["vp_to_np"] += 1
                    dist_stats[d_bin]["vp_to_np"] += 1
                    pos_stats[p_bin]["vp_to_np"] += 1

                error_examples.append(
                    {
                        "sent_idx": sent_idx,
                        "status": f"ERROR ({err_type})",
                        "err_type": err_type,
                        "prep": g_pp.prep,
                        "pp_span": f"{g_pp.span} '{' '.join(tokens[g_pp.span[0]:g_pp.span[1]])}'",
                        "sentence": " ".join(g_raw.leaves()),
                        "gold_tree": g_raw.pformat(margin=10000),
                        "pred_tree": p_raw.pformat(margin=10000),
                    }
                )

    # 1. PP bracket precision / recall / F1
    pp_prec = 100.0 * matched_pp_brackets / total_pred_pp if total_pred_pp else 0.0
    pp_rec = 100.0 * matched_pp_brackets / total_gold_pp if total_gold_pp else 0.0
    pp_f1 = (2.0 * pp_prec * pp_rec / (pp_prec + pp_rec)) if (pp_prec + pp_rec) else 0.0

    # 2. Confusion matrix CSV
    np_np = confusion[("NP", "NP")]
    np_vp = confusion[("NP", "VP")]
    vp_np = confusion[("VP", "NP")]
    vp_vp = confusion[("VP", "VP")]
    total_matched_np_vp = np_np + np_vp + vp_np + vp_vp

    conf_df = pd.DataFrame(
        [
            {"gold_attach": "NP", "pred_NP": np_np, "pred_VP": np_vp, "total": np_np + np_vp},
            {"gold_attach": "VP", "pred_NP": vp_np, "pred_VP": vp_vp, "total": vp_np + vp_vp},
        ]
    )
    conf_df.to_csv(results_dir / "pp_confusion.csv", index=False)

    # 3. Baselines vs PCFG accuracy
    pcfg_acc = 100.0 * (np_np + vp_vp) / total_matched_np_vp if total_matched_np_vp else 0.0
    always_low_np_acc = 100.0 * (np_np + np_vp) / total_matched_np_vp if total_matched_np_vp else 0.0
    always_high_vp_acc = 100.0 * (vp_np + vp_vp) / total_matched_np_vp if total_matched_np_vp else 0.0

    summary_rows = [
        {"metric": "total_gold_pp", "value": total_gold_pp},
        {"metric": "total_pred_pp", "value": total_pred_pp},
        {"metric": "matched_pp_spans", "value": matched_pp_brackets},
        {"metric": "pp_bracket_precision_pct", "value": round(pp_prec, 4)},
        {"metric": "pp_bracket_recall_pct", "value": round(pp_rec, 4)},
        {"metric": "pp_bracket_f1_pct", "value": round(pp_f1, 4)},
        {"metric": "matched_np_vp_pps", "value": total_matched_np_vp},
        {"metric": "unmatched_gold_np_vp_pps", "value": unmatched_np_vp},
        {"metric": "other_pred_parent_np_vp_pps", "value": other_attach_np_vp},
        {"metric": "pcfg_pp_attachment_acc_pct", "value": round(pcfg_acc, 4)},
        {"metric": "baseline_always_low_np_acc_pct", "value": round(always_low_np_acc, 4)},
        {"metric": "baseline_always_high_vp_acc_pct", "value": round(always_high_vp_acc, 4)},
    ]
    pd.DataFrame(summary_rows).to_csv(results_dir / "pp_summary.csv", index=False)

    # 4. Breakdown by preposition
    prep_rows = []
    for prep in TARGET_PREPS + ["other"]:
        st = prep_stats[prep]
        m = st["matched"]
        c = st["correct"]
        g_all = st["gold_np_vp"]
        g_np = st["gold_np"]
        prep_rows.append(
            {
                "preposition": prep,
                "gold_np_vp": g_all,
                "matched_np_vp": m,
                "correct": c,
                "accuracy_pct": round(100.0 * c / m, 4) if m else 0.0,
                "np_to_vp_errors": st["np_to_vp"],
                "vp_to_np_errors": st["vp_to_np"],
                "gold_np_rate_pct": round(100.0 * g_np / g_all, 4) if g_all else 0.0,
            }
        )
    pd.DataFrame(prep_rows).to_csv(results_dir / "pp_by_preposition.csv", index=False)

    # 5. Breakdown by distance and sentence position
    dist_rows = []
    for d_bin in ["1-2", "3-5", "6-10", "11+"]:
        st = dist_stats[d_bin]
        m = st["matched"]
        c = st["correct"]
        dist_rows.append(
            {
                "dimension": "distance_from_parent_start",
                "bin": d_bin,
                "matched_np_vp": m,
                "correct": c,
                "accuracy_pct": round(100.0 * c / m, 4) if m else 0.0,
                "np_to_vp_errors": st["np_to_vp"],
                "vp_to_np_errors": st["vp_to_np"],
            }
        )
    for p_bin in ["0-4", "5-9", "10-14", "15-24"]:
        st = pos_stats[p_bin]
        m = st["matched"]
        c = st["correct"]
        dist_rows.append(
            {
                "dimension": "pp_start_token_position",
                "bin": p_bin,
                "matched_np_vp": m,
                "correct": c,
                "accuracy_pct": round(100.0 * c / m, 4) if m else 0.0,
                "np_to_vp_errors": st["np_to_vp"],
                "vp_to_np_errors": st["vp_to_np"],
            }
        )
    pd.DataFrame(dist_rows).to_csv(results_dir / "pp_by_distance.csv", index=False)

    # 6. Representative error dump (20 errors mixing NP->VP and VP->NP + correct examples)
    np_vp_errs = [e for e in error_examples if e["err_type"] == "NP->VP"]
    vp_np_errs = [e for e in error_examples if e["err_type"] == "VP->NP"]
    selected_errors: List[Dict[str, object]] = []
    seen_sents = set()
    i, j = 0, 0
    while len(selected_errors) < 20 and (i < len(np_vp_errs) or j < len(vp_np_errs)):
        if i < len(np_vp_errs):
            cand = np_vp_errs[i]
            i += 1
            if cand["sent_idx"] not in seen_sents:
                selected_errors.append(cand)
                seen_sents.add(cand["sent_idx"])
        if len(selected_errors) >= 20:
            break
        if j < len(vp_np_errs):
            cand = vp_np_errs[j]
            j += 1
            if cand["sent_idx"] not in seen_sents:
                selected_errors.append(cand)
                seen_sents.add(cand["sent_idx"])

    # Fill up to 20 if duplicate-sentence filtering left fewer
    for cand in error_examples:
        if len(selected_errors) >= 20:
            break
        if cand not in selected_errors:
            selected_errors.append(cand)

    selected_correct = []
    seen_corr = set()
    for c in correct_examples:
        if c["sent_idx"] not in seen_corr and len(selected_correct) < 4:
            selected_correct.append(c)
            seen_corr.add(c["sent_idx"])

    lines: List[str] = [
        "=== PP ATTACHMENT ERROR CASES (20 REPRESENTATIVE ERRORS) ===",
        "",
    ]
    for idx, ex in enumerate(selected_errors, start=1):
        lines.append(f"[{idx}] {ex['status']} | prep='{ex['prep']}' | PP span={ex['pp_span']}")
        lines.append(f"Sentence: {ex['sentence']}")
        lines.append(f"Gold Tree: {ex['gold_tree']}")
        lines.append(f"Pred Tree: {ex['pred_tree']}")
        lines.append("")

    lines.append("=== CORRECTLY RESOLVED PP ATTACHMENT CASES ===")
    lines.append("")
    for idx, ex in enumerate(selected_correct, start=1):
        lines.append(f"[C{idx}] {ex['status']} | prep='{ex['prep']}' | PP span={ex['pp_span']}")
        lines.append(f"Sentence: {ex['sentence']}")
        lines.append(f"Gold Tree: {ex['gold_tree']}")
        lines.append(f"Pred Tree: {ex['pred_tree']}")
        lines.append("")

    with open(results_dir / "pp_errors.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {
        "pp_prec": pp_prec,
        "pp_rec": pp_rec,
        "pp_f1": pp_f1,
        "pcfg_acc": pcfg_acc,
        "always_low_np_acc": always_low_np_acc,
        "always_high_vp_acc": always_high_vp_acc,
        "total_matched_np_vp": total_matched_np_vp,
    }
