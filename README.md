# PCFG and CKY Parsing Implementation

Reproducible Python 3.10+ implementation of Maximum-Likelihood Probabilistic Context-Free Grammar (PCFG) induction, Chomsky Normal Form (CNF) conversion, Viterbi CKY chart parsing, `evalb`-style evaluation, PP-attachment error analysis, and grayscale publication figures on the Penn Treebank WSJ sample (`nltk.corpus.treebank`).

## Repository Layout

- `run_all.py`: Master script that runs the entire pipeline end-to-end (data prep, CNF examples, grammar induction, experiments, CKY worked example, PP error analysis, grayscale figures, and `pytest`).
- `requirements.txt`: Python dependencies.
- `src/data.py`: Loads NLTK `treebank`, removes `-NONE-` traces and empty nodes, strips function tags/indices (`NP-SBJ-1 -> NP`), keeps punctuation, creates reproducible 80/10/10 splits (`seed=42`), and saves `results/split.json`, `results/data_stats.csv`, and `results/length_histogram.csv`.
- `src/cnf.py`: From-scratch CNF converter (`parent_annotate`, `collapse_unary`, `binarize_tree` with horizontal Markovization `h in {inf, 2, 1, 0}` and vertical Markovization `v in {1, 2}`) plus exact lossless inverse (`from_cnf`) and `results/cnf_examples.txt`.
- `src/grammar.py`: MLE rule estimation in log-probabilities (`binary_rules`, `lexical_rules`, `start_probs`), morphological UNK signature classes (`UNK-NUM`, `UNK-HYPHEN`, `UNK-CAP`, `UNK-ING`, `UNK-ED`, `UNK-S`, `UNK`) with threshold `k`, sum-to-1 assertions (`tol=1e-9`), and exports `results/grammar_stats.csv` and `results/top_rules.csv`.
- `src/cky.py`: From-scratch Viterbi CKY parser indexed by `(left, right)` child with optional per-cell beam pruning, full backpointer tree reconstruction, `None` return on unparseable sentences, and `results/worked_example_chart.txt`.
- `src/evalb.py`: Own COLLINS.prm-style bracket evaluation (ignores punctuation preterminals, deletes `TOP`/`ROOT`, excludes preterminals) with `<=15` and `<=25` token regimes, coverage, crossing brackets, exact match, tagging accuracy, and `PYEVALB` cross-check (`results/evalb_crosscheck.txt`).
- `src/experiments.py`: Runs baseline, beam pruning, horizontal/vertical Markovization ablations, UNK threshold ablations, learning curve, runtime vs length cubic fit, per-label F1, and single final test evaluation (`results/*.csv`, `results/runtime_fit.json`).
- `src/pp_analysis.py`: Computes 2x2 PP attachment confusion matrix (`NP` vs `VP`), PP bracket P/R/F1, PCFG vs always-low (`NP`) and always-high (`VP`) baselines, breakdown by preposition and distance/position, and 20+ representative case dumps (`results/pp_*.csv`, `results/pp_errors.txt`).
- `src/make_figures.py`: Generates 10 grayscale-only 300-DPI PNG figures in `figures/`.
- `tests/`: Unit tests (`test_cnf.py`, `test_cky.py`, `test_evalb.py`).

## How to Run

1. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```
2. Run the complete pipeline from the `pcfg_cky` directory in Command Prompt (`cmd`):
   ```cmd
   cd /d C:\Users\nandi\.gemini\antigravity\scratch\pcfg_cky
   python run_all.py
   ```
3. Run unit tests standalone:
   ```cmd
   pytest tests -v
   ```

## Expected Runtime

On a typical CPU-only laptop/desktop, `python run_all.py` completes end-to-end in approximately 3 to 4 minutes (including all ablations across `<=25` token dev/test splits, figure rendering, and `pytest`).
