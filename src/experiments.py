"""Run baseline, Markovization, UNK, learning curve, beam, and runtime experiments."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from nltk.tree import Tree

from src.cky import cky_parse
from src.evalb import (
    crosscheck_with_pyevalb,
    evaluate_corpus,
    per_label_f1,
)
from src.grammar import PCFG, export_grammar_reports, induce_pcfg

MAX_LEN = 25


def _parse_dataset(
    trees: List[Tree],
    grammar: PCFG,
    beam_size: Optional[int] = None,
    max_len: int = MAX_LEN,
) -> Tuple[List[Tree], List[Optional[Tree]], float]:
    """Filter trees by max_len and parse all of them, returning (gold, pred, total_seconds)."""
    subset = [t for t in trees if len(t.leaves()) <= max_len]
    preds: List[Optional[Tree]] = []
    t0 = time.perf_counter()
    for t in subset:
        res = cky_parse(t.leaves(), grammar, beam_size=beam_size, un_cnf=True)
        preds.append(res.tree if res is not None else None)
    elapsed = time.perf_counter() - t0
    return subset, preds, elapsed


def _eval_two_regimes(
    gold_25: List[Tree],
    preds_25: List[Optional[Tree]],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute evalb metrics for <=15 and <=25 regimes from <=25 predictions."""
    g15: List[Tree] = []
    p15: List[Optional[Tree]] = []
    for g, p in zip(gold_25, preds_25):
        if len(g.leaves()) <= 15:
            g15.append(g)
            p15.append(p)
    s15 = evaluate_corpus(g15, p15, regime="<=15").to_dict()
    s25 = evaluate_corpus(gold_25, preds_25, regime="<=25").to_dict()
    return s15, s25


def run_all_experiments(
    train_trees: List[Tree],
    dev_trees: List[Tree],
    test_trees: List[Tree],
    results_dir: Path,
) -> Dict[str, object]:
    """Execute experiments (a)-(h) and save all CSV/JSON artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # (a) Baseline PCFG (h=inf, v=1, k=2) on dev and test
    # ------------------------------------------------------------------
    print("[Exp a] Training baseline PCFG (h=inf, v=1, k=2)...")
    baseline_grammar = induce_pcfg(train_trees, h=math.inf, v=1, unk_threshold=2)
    export_grammar_reports(baseline_grammar, results_dir)
    base_stats = baseline_grammar.stats_dict()

    dev_g25, dev_p25, dev_time = _parse_dataset(dev_trees, baseline_grammar)
    dev_s15, dev_s25 = _eval_two_regimes(dev_g25, dev_p25)

    # Cross-check own evalb against PYEVALB on dev <= 25
    max_diff = crosscheck_with_pyevalb(
        dev_g25, dev_p25, results_dir / "evalb_crosscheck.txt"
    )
    print(f"[Evalb] Max diff vs PYEVALB on dev <=25: {max_diff:.3e}")

    test_g25, test_p25, test_time = _parse_dataset(test_trees, baseline_grammar)
    test_s15, test_s25 = _eval_two_regimes(test_g25, test_p25)

    baseline_rows = []
    for split_name, elapsed, s_dict in [
        ("dev", dev_time, dev_s15),
        ("dev", dev_time, dev_s25),
        ("test", test_time, test_s15),
        ("test", test_time, test_s25),
    ]:
        row = {
            "split": split_name,
            "max_len_cap": MAX_LEN,
            "parse_time_sec": round(elapsed, 4),
            **s_dict,
        }
        baseline_rows.append(row)
    pd.DataFrame(baseline_rows).to_csv(
        results_dir / "baseline_results.csv", index=False
    )

    # Optional beam pruning ablation (Section 5.2) on dev <= 25
    print("[Exp beam] Running beam pruning ablation on dev <=25...")
    beam_rows = []
    for beam in [None, 50, 30, 15, 10]:
        g25, p25, elapsed = _parse_dataset(dev_trees, baseline_grammar, beam_size=beam)
        s15, s25 = _eval_two_regimes(g25, p25)
        beam_rows.append(
            {
                "beam_size": "none" if beam is None else str(beam),
                "parse_time_sec": round(elapsed, 4),
                "sec_per_sentence": round(elapsed / len(g25), 4),
                "f1_le15": s15["f1"],
                "coverage_le15": s15["coverage"],
                "precision_le25": s25["precision"],
                "recall_le25": s25["recall"],
                "f1_le25": s25["f1"],
                "coverage_le25": s25["coverage"],
            }
        )
    pd.DataFrame(beam_rows).to_csv(results_dir / "beam_pruning.csv", index=False)

    # ------------------------------------------------------------------
    # (b) Horizontal Markov order ablation: h in {inf, 2, 1, 0}
    # ------------------------------------------------------------------
    print("[Exp b] Running horizontal Markovization ablation (h in inf,2,1,0)...")
    h_rows = []
    dev_candidates: List[Dict[str, object]] = []

    for h_val in [math.inf, 2, 1, 0]:
        h_label = "inf" if math.isinf(h_val) else str(h_val)
        if math.isinf(h_val):
            gram = baseline_grammar
            g25, p25, elapsed = dev_g25, dev_p25, dev_time
            s15, s25 = dev_s15, dev_s25
        else:
            gram = induce_pcfg(train_trees, h=h_val, v=1, unk_threshold=2)
            g25, p25, elapsed = _parse_dataset(dev_trees, gram)
            s15, s25 = _eval_two_regimes(g25, p25)

        st = gram.stats_dict()
        row = {
            "h": h_label,
            "v": 1,
            "k": 2,
            **st,
            "parse_time_sec": round(elapsed, 4),
            "f1_le15": s15["f1"],
            "coverage_le15": s15["coverage"],
            "precision_le25": s25["precision"],
            "recall_le25": s25["recall"],
            "f1_le25": s25["f1"],
            "coverage_le25": s25["coverage"],
            "tag_acc_le25": s25["tag_accuracy"],
        }
        h_rows.append(row)
        dev_candidates.append(
            {"config_name": f"h={h_label},v=1,k=2", "h": h_val, "v": 1, "k": 2, "dev_f1_le25": s25["f1"], "grammar": gram}
        )
    pd.DataFrame(h_rows).to_csv(
        results_dir / "markov_horizontal_ablation.csv", index=False
    )

    # ------------------------------------------------------------------
    # (c) Vertical Markovization: v=1 vs v=2 (and h in {inf, 2, 1})
    # ------------------------------------------------------------------
    print("[Exp c] Running vertical Markovization ablation (v=1 vs v=2)...")
    v_rows = []
    for v_val, h_val in [(1, math.inf), (2, math.inf), (2, 2), (2, 1)]:
        h_label = "inf" if math.isinf(h_val) else str(h_val)
        if v_val == 1 and math.isinf(h_val):
            gram = baseline_grammar
            g25, p25, elapsed = dev_g25, dev_p25, dev_time
            s15, s25 = dev_s15, dev_s25
        else:
            gram = induce_pcfg(train_trees, h=h_val, v=v_val, unk_threshold=2)
            g25, p25, elapsed = _parse_dataset(dev_trees, gram)
            s15, s25 = _eval_two_regimes(g25, p25)

        st = gram.stats_dict()
        v_rows.append(
            {
                "v": v_val,
                "h": h_label,
                "k": 2,
                **st,
                "parse_time_sec": round(elapsed, 4),
                "f1_le15": s15["f1"],
                "coverage_le15": s15["coverage"],
                "precision_le25": s25["precision"],
                "recall_le25": s25["recall"],
                "f1_le25": s25["f1"],
                "coverage_le25": s25["coverage"],
                "tag_acc_le25": s25["tag_accuracy"],
            }
        )
        dev_candidates.append(
            {"config_name": f"h={h_label},v={v_val},k=2", "h": h_val, "v": v_val, "k": 2, "dev_f1_le25": s25["f1"], "grammar": gram}
        )
    pd.DataFrame(v_rows).to_csv(
        results_dir / "markov_vertical_ablation.csv", index=False
    )

    # ------------------------------------------------------------------
    # (d) UNK threshold ablation: k in {1, 2, 3, 5}
    # ------------------------------------------------------------------
    print("[Exp d] Running UNK threshold ablation (k in 1,2,3,5)...")
    unk_rows = []
    for k_val in [1, 2, 3, 5]:
        if k_val == 2:
            gram = baseline_grammar
            g25, p25, elapsed = dev_g25, dev_p25, dev_time
            s15, s25 = dev_s15, dev_s25
        else:
            gram = induce_pcfg(train_trees, h=math.inf, v=1, unk_threshold=k_val)
            g25, p25, elapsed = _parse_dataset(dev_trees, gram)
            s15, s25 = _eval_two_regimes(g25, p25)

        st = gram.stats_dict()
        unk_rows.append(
            {
                "k": k_val,
                "h": "inf",
                "v": 1,
                **st,
                "f1_le15": s15["f1"],
                "coverage_le15": s15["coverage"],
                "precision_le25": s25["precision"],
                "recall_le25": s25["recall"],
                "f1_le25": s25["f1"],
                "coverage_le25": s25["coverage"],
                "tag_acc_le25": s25["tag_accuracy"],
            }
        )
        dev_candidates.append(
            {"config_name": f"h=inf,v=1,k={k_val}", "h": math.inf, "v": 1, "k": k_val, "dev_f1_le25": s25["f1"], "grammar": gram}
        )
    pd.DataFrame(unk_rows).to_csv(results_dir / "unk_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # (e) Learning curve: 10%, 25%, 50%, 75%, 100% of training set -> test F1
    # ------------------------------------------------------------------
    print("[Exp e] Running learning curve (10%..100% train -> test)...")
    lc_rows = []
    n_train = len(train_trees)
    for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
        sub_n = max(1, int(round(frac * n_train)))
        if frac == 1.00:
            gram = baseline_grammar
            g25, p25 = test_g25, test_p25
            s15, s25 = test_s15, test_s25
        else:
            gram = induce_pcfg(train_trees[:sub_n], h=math.inf, v=1, unk_threshold=2)
            g25, p25, _ = _parse_dataset(test_trees, gram)
            s15, s25 = _eval_two_regimes(g25, p25)

        st = gram.stats_dict()
        lc_rows.append(
            {
                "train_fraction_pct": int(round(frac * 100)),
                "train_sentences": sub_n,
                "num_total_rules": st["num_total_rules"],
                "f1_le15": s15["f1"],
                "coverage_le15": s15["coverage"],
                "precision_le25": s25["precision"],
                "recall_le25": s25["recall"],
                "f1_le25": s25["f1"],
                "coverage_le25": s25["coverage"],
            }
        )
    pd.DataFrame(lc_rows).to_csv(results_dir / "learning_curve.csv", index=False)

    # ------------------------------------------------------------------
    # (f) Runtime vs sentence length (lengths 5..25) + cubic fit
    # ------------------------------------------------------------------
    print("[Exp f] Measuring runtime vs sentence length (5..25)...")
    pool_trees = dev_trees + test_trees
    by_len: Dict[int, List[Tree]] = {L: [] for L in range(5, 26)}
    for t in pool_trees:
        L = len(t.leaves())
        if 5 <= L <= 25:
            by_len[L].append(t)

    rt_rows = []
    lengths_arr: List[float] = []
    means_arr: List[float] = []
    for L in range(5, 26):
        sents = by_len[L][:20]
        times: List[float] = []
        for t in sents:
            t0 = time.perf_counter()
            cky_parse(t.leaves(), baseline_grammar, beam_size=None, un_cnf=True)
            times.append(time.perf_counter() - t0)
        mean_ms = 1000.0 * (sum(times) / len(times)) if times else 0.0
        std_ms = 1000.0 * float(np.std(times)) if times else 0.0
        lengths_arr.append(float(L))
        means_arr.append(mean_ms)
        rt_rows.append(
            {
                "length": L,
                "num_sentences": len(sents),
                "mean_time_ms": round(mean_ms, 4),
                "std_time_ms": round(std_ms, 4),
            }
        )

    x = np.array(lengths_arr)
    y = np.array(means_arr)
    coeffs = np.polyfit(x, y, 3)
    y_pred = np.polyval(coeffs, x)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_cubic = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    # Also fit pure cubic c * n^3
    c_pure = float(np.sum((x ** 3) * y) / np.sum(x ** 6))
    y_pure = c_pure * (x ** 3)
    r2_pure = 1.0 - float(np.sum((y - y_pure) ** 2)) / ss_tot if ss_tot > 0 else 1.0

    for idx, row in enumerate(rt_rows):
        row["cubic_fit_ms"] = round(float(y_pred[idx]), 4)
    pd.DataFrame(rt_rows).to_csv(results_dir / "runtime_vs_length.csv", index=False)

    with open(results_dir / "runtime_fit.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "degree": 3,
                "coeffs_desc": [float(c) for c in coeffs],
                "formula": (
                    f"{coeffs[0]:.6e}*n^3 + {coeffs[1]:.6e}*n^2 "
                    f"+ {coeffs[2]:.6e}*n + {coeffs[3]:.6e}"
                ),
                "r2_cubic": round(r2_cubic, 6),
                "pure_cubic_coeff": float(c_pure),
                "r2_pure_cubic": round(r2_pure, 6),
            },
            f,
            indent=2,
        )

    # ------------------------------------------------------------------
    # (h) Select best configuration on dev, then evaluate ONCE on test
    # ------------------------------------------------------------------
    best_cand = max(dev_candidates, key=lambda c: float(c["dev_f1_le25"]))
    print(
        f"[Exp h] Best config on dev <=25: {best_cand['config_name']} "
        f"(dev F1={best_cand['dev_f1_le25']:.2f})"
    )
    best_grammar: PCFG = best_cand["grammar"]  # type: ignore[assignment]
    if best_cand["config_name"] == "h=inf,v=1,k=2":
        best_test_g25, best_test_p25, best_test_time = test_g25, test_p25, test_time
        best_test_s15, best_test_s25 = test_s15, test_s25
    else:
        best_test_g25, best_test_p25, best_test_time = _parse_dataset(
            test_trees, best_grammar
        )
        best_test_s15, best_test_s25 = _eval_two_regimes(
            best_test_g25, best_test_p25
        )

    # ------------------------------------------------------------------
    # (g) Per-label F1 for 10 most frequent labels (using best config on test, and baseline on dev)
    # ------------------------------------------------------------------
    print("[Exp g] Computing per-label F1 for top 10 constituent labels...")
    per_label_test = per_label_f1(best_test_g25, best_test_p25, top_k=10)
    for row in per_label_test:
        row["split"] = "test_best"
    per_label_dev = per_label_f1(dev_g25, dev_p25, top_k=10)
    for row in per_label_dev:
        row["split"] = "dev_baseline"
    pd.DataFrame(per_label_test + per_label_dev).to_csv(
        results_dir / "per_label_f1.csv", index=False
    )

    final_rows = [
        {
            "model": "baseline (h=inf,v=1,k=2)",
            "split": "dev",
            "max_len_cap": MAX_LEN,
            **dev_s15,
        },
        {
            "model": "baseline (h=inf,v=1,k=2)",
            "split": "dev",
            "max_len_cap": MAX_LEN,
            **dev_s25,
        },
        {
            "model": "baseline (h=inf,v=1,k=2)",
            "split": "test",
            "max_len_cap": MAX_LEN,
            **test_s15,
        },
        {
            "model": "baseline (h=inf,v=1,k=2)",
            "split": "test",
            "max_len_cap": MAX_LEN,
            **test_s25,
        },
        {
            "model": f"best ({best_cand['config_name']})",
            "split": "test",
            "max_len_cap": MAX_LEN,
            **best_test_s15,
        },
        {
            "model": f"best ({best_cand['config_name']})",
            "split": "test",
            "max_len_cap": MAX_LEN,
            **best_test_s25,
        },
    ]
    pd.DataFrame(final_rows).to_csv(
        results_dir / "final_test_results.csv", index=False
    )

    return {
        "baseline_grammar": baseline_grammar,
        "best_grammar": best_grammar,
        "best_config_name": best_cand["config_name"],
        "test_gold_25": best_test_g25,
        "test_pred_25": best_test_p25,
        "baseline_stats": base_stats,
        "dev_s25": dev_s25,
        "test_s25": test_s25,
        "best_test_s25": best_test_s25,
    }
