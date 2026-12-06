"""Unit tests for PCFG induction and Viterbi CKY parser."""

import math
import sys
from pathlib import Path

from nltk.tree import Tree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cky import cky_parse
from src.cnf import is_preterminal
from src.grammar import induce_pcfg


def _tree_rule_prob_product(tree: Tree, grammar) -> float:
    """Compute exact P(TOP -> root) * prod P(rule) for a CNF tree."""
    prob = math.exp(grammar.start_probs[tree.label()])

    def _walk(node: Tree) -> float:
        if is_preterminal(node):
            mapped = grammar.map_word(node[0])
            return math.exp(grammar.lexical_rules[node.label()][mapped])
        b_lbl = node[0].label()
        c_lbl = node[1].label()
        p = math.exp(grammar.binary_rules[node.label()][(b_lbl, c_lbl)])
        return p * _walk(node[0]) * _walk(node[1])

    return prob * _walk(tree)


def test_cky_toy_grammar_hand_computed() -> None:
    """Verify CKY selects the highest-probability parse on an ambiguous PP-attachment toy grammar."""
    # Two trees with PP attaching to VP (count 2) vs NP (count 1)
    t_vp1 = Tree("S", [
        Tree("NP", [Tree("PRP", ["I"])]),
        Tree("VP", [
            Tree("VBD", ["saw"]),
            Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["man"])]),
            Tree("PP", [Tree("IN", ["with"]), Tree("NP", [Tree("DT", ["a"]), Tree("NN", ["telescope"])])]),
        ]),
    ])
    t_vp2 = Tree("S", [
        Tree("NP", [Tree("PRP", ["I"])]),
        Tree("VP", [
            Tree("VBD", ["saw"]),
            Tree("NP", [Tree("DT", ["a"]), Tree("NN", ["man"])]),
            Tree("PP", [Tree("IN", ["with"]), Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["telescope"])])]),
        ]),
    ])
    t_np = Tree("S", [
        Tree("NP", [Tree("PRP", ["I"])]),
        Tree("VP", [
            Tree("VBD", ["saw"]),
            Tree("NP", [
                Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["man"])]),
                Tree("PP", [Tree("IN", ["with"]), Tree("NP", [Tree("DT", ["a"]), Tree("NN", ["telescope"])])]),
            ]),
        ]),
    ])

    grammar = induce_pcfg([t_vp1, t_vp2, t_np], h=math.inf, v=1, unk_threshold=1)
    tokens = ["I", "saw", "the", "man", "with", "a", "telescope"]
    res = cky_parse(tokens, grammar)
    assert res is not None
    assert res.tree is not None

    # VP attachment appears twice vs NP attachment once -> VP wins; verify exact probability match
    assert res.tree == t_vp1
    expected_prob = _tree_rule_prob_product(res.cnf_tree, grammar)
    assert math.isclose(math.exp(res.log_prob), expected_prob, rel_tol=1e-9, abs_tol=1e-12)


def test_cky_returns_none_for_ungrammatical_input() -> None:
    t = Tree("S", [Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["cat"])]), Tree("VP", [Tree("VBZ", ["sleeps"])])])
    grammar = induce_pcfg([t], h=math.inf, v=1, unk_threshold=1)
    assert cky_parse(["sleeps", "the", "cat"], grammar) is None
    assert cky_parse(["unknownword", "sleeps"], grammar) is None


def test_cky_probability_equals_rule_product_on_wsj_sample() -> None:
    t1 = Tree("S", [
        Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["dog"])]),
        Tree("VP", [Tree("VBD", ["chased"]), Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["cat"])])]),
    ])
    t2 = Tree("S", [
        Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["cat"])]),
        Tree("VP", [Tree("VBD", ["chased"]), Tree("NP", [Tree("DT", ["the"]), Tree("NN", ["dog"])])]),
    ])
    grammar = induce_pcfg([t1, t2], h=math.inf, v=1, unk_threshold=1)
    res = cky_parse(["the", "dog", "chased", "the", "cat"], grammar)
    assert res is not None and res.cnf_tree is not None
    expected_prob = _tree_rule_prob_product(res.cnf_tree, grammar)
    assert math.isclose(math.exp(res.log_prob), expected_prob, rel_tol=1e-9, abs_tol=1e-12)
