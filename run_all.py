"""End-to-end reproducible runner for the PCFG + CKY parsing project."""

from __future__ import annotations

import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from nltk.tree import Tree

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cky import ParseResult, cky_parse, save_worked_example
from src.cnf import save_cnf_examples
from src.data import SEED, prepare_data
from src.evalb import strip_for_evalb
from src.experiments import run_all_experiments
from src.grammar import PCFG
from src.make_figures import generate_all_figures
from src.pp_analysis import analyze_pp_attachment


def _pick_worked_example(
    dev_trees: List[Tree],
    grammar: PCFG,
) -> Tuple[List[str], ParseResult]:
    """Select a short (5-7 token) dev sentence that parses cleanly for the CKY worked example."""
    candidates: List[Tuple[int, List[str], ParseResult]] = []
    for t in dev_trees:
        toks = t.leaves()
        if 5 <= len(toks) <= 7:
            res = cky_parse(toks, grammar, beam_size=None, un_cnf=True)
            if res is not None and res.tree is not None:
                has_pp = any(st.label() == "PP" for st in res.tree.subtrees())
                score = (0 if has_pp else 1, abs(len(toks) - 6))
                candidates.append((score[0] * 10 + score[1], toks, res))
                if has_pp and len(toks) == 6:
                    break

    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, toks, res = candidates[0]
        return toks, res

    fallback = ["The", "cat", "sat", "on", "the", "mat", "."]
    res = cky_parse(fallback, grammar)
    assert res is not None
    return fallback, res


def _pick_tree_comparison_example(
    gold_trees: List[Tree],
    pred_trees: List[Optional[Tree]],
    results_dir: Path,
) -> Tuple[Tree, Tree]:
    """Select the shortest PP-attachment error sentence for clear visualization."""
    import re

    pp_err_path = results_dir / "pp_errors.txt"
    if pp_err_path.exists():
        txt = pp_err_path.read_text(encoding="utf-8")
        blocks = re.findall(r"Gold Tree: (.*?)\nPred Tree: (.*?)\n", txt)
        if blocks:
            pairs = [(Tree.fromstring(gt), Tree.fromstring(pt)) for gt, pt in blocks]
            pairs.sort(key=lambda gp: len(gp[0].leaves()))
            return pairs[0]

    fallback_pair: Optional[Tuple[Tree, Tree]] = None
    for g, p in zip(gold_trees, pred_trees):
        if p is None:
            continue
        g_clean = strip_for_evalb(g)
        p_clean = strip_for_evalb(p)
        if g_clean is None or p_clean is None:
            continue
        n_tok = len(g_clean.leaves())
        if 6 <= n_tok <= 12:
            has_pp = any(st.label() == "PP" for st in g_clean.subtrees())
            if has_pp:
                if g_clean != p_clean:
                    return g, p
                if fallback_pair is None:
                    fallback_pair = (g, p)
    if fallback_pair is not None:
        return fallback_pair
    for g, p in zip(gold_trees, pred_trees):
        if p is not None:
            return g, p
    raise RuntimeError("No parsed test sentence available for figure generation.")


def main() -> None:
    t_start = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)

    print("=== STEP 1: Preparing WSJ Treebank Data (seed=42) ===")
    train_trees, dev_trees, test_trees, _ = prepare_data(RESULTS_DIR, seed=SEED)
    print(f"Splits: train={len(train_trees)}, dev={len(dev_trees)}, test={len(test_trees)}")

    print("\n=== STEP 2: Saving CNF Before/After Examples ===")
    save_cnf_examples(train_trees, RESULTS_DIR / "cnf_examples.txt", num_examples=5)

    print("\n=== STEP 3-6: Grammar Induction, CKY Parsing, Evalb Cross-Check & Experiments ===")
    exp_out = run_all_experiments(train_trees, dev_trees, test_trees, RESULTS_DIR)

    baseline_grammar: PCFG = exp_out["baseline_grammar"]  # type: ignore[assignment]
    worked_tokens, worked_res = _pick_worked_example(dev_trees, baseline_grammar)
    save_worked_example(worked_tokens, baseline_grammar, RESULTS_DIR / "worked_example_chart.txt")
    print(f"Worked example ({len(worked_tokens)} tokens): {' '.join(worked_tokens)}")

    print("\n=== STEP 7: Running PP Attachment Error Analysis on Test Set ===")
    test_gold_25: List[Tree] = exp_out["test_gold_25"]  # type: ignore[assignment]
    test_pred_25: List[Optional[Tree]] = exp_out["test_pred_25"]  # type: ignore[assignment]
    pp_out = analyze_pp_attachment(test_gold_25, test_pred_25, RESULTS_DIR)
    print(
        f"PP Attachment Acc={pp_out['pcfg_acc']:.2f}% | "
        f"Always-NP={pp_out['always_low_np_acc']:.2f}% | "
        f"Always-VP={pp_out['always_high_vp_acc']:.2f}%"
    )

    print("\n=== STEP 8: Generating 10 Grayscale Figures (300 DPI) ===")
    ex_gold, ex_pred = _pick_tree_comparison_example(test_gold_25, test_pred_25, RESULTS_DIR)
    generate_all_figures(
        RESULTS_DIR,
        FIGURES_DIR,
        worked_tokens,
        worked_res,
        ex_gold,
        ex_pred,
    )

    print("\n=== STEP 9: Running Unit Tests (pytest) ===")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v"],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed with exit code {proc.returncode}")

    total_sec = time.perf_counter() - t_start
    print(f"\nALL STEPS COMPLETED SUCCESSFULLY in {total_sec:.1f}s.")


if __name__ == "__main__":
    main()
