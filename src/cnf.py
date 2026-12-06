"""Chomsky Normal Form (CNF) conversion and exact inverse implemented from scratch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Union

from nltk.tree import Tree


def is_preterminal(tree: Tree) -> bool:
    """Return True if tree is a preterminal node dominating a single terminal word."""
    return isinstance(tree, Tree) and len(tree) == 1 and isinstance(tree[0], str)


def is_binarized_label(label: str) -> bool:
    """Return True if label is an intermediate binarization symbol like NP|<DT-JJ>."""
    return "|<" in label and label.endswith(">")


def strip_parent_annotation(label: str) -> str:
    """Remove vertical Markovization parent annotation (^PARENT) if present."""
    if "^" in label and not is_binarized_label(label):
        return label.split("^", 1)[0]
    return label


def parent_annotate(tree: Tree, v: int = 1, parent_label: str | None = None) -> Tree:
    """Apply vertical Markovization (v=1: none, v=2: annotate non-preterminals with parent)."""
    if isinstance(tree, str):
        return tree
    if is_preterminal(tree):
        return Tree(tree.label(), [tree[0]])

    base_label = tree.label()
    if v >= 2 and parent_label is not None:
        new_label = f"{base_label}^{parent_label}"
    else:
        new_label = base_label

    new_children = [parent_annotate(child, v=v, parent_label=base_label) for child in tree]
    return Tree(new_label, new_children)


def collapse_unary(tree: Tree) -> Tree:
    """Collapse unary chains A -> B -> C into A+B+C, keeping POS preterminals collapsed."""
    if isinstance(tree, str):
        return tree
    if is_preterminal(tree):
        return Tree(tree.label(), [tree[0]])

    label = tree.label()
    children: List[Union[Tree, str]] = [collapse_unary(c) for c in tree]

    while len(children) == 1 and isinstance(children[0], Tree):
        only_child = children[0]
        label = f"{label}+{only_child.label()}"
        children = list(only_child)

    return Tree(label, children)


def binarize_tree(tree: Tree, h: float = math.inf) -> Tree:
    """Right-factor n-ary rules with horizontal Markovization of order h."""
    if isinstance(tree, str):
        return tree
    if is_preterminal(tree):
        return Tree(tree.label(), [tree[0]])

    children = [binarize_tree(c, h=h) for c in tree]
    parent_label = tree.label()

    if len(children) <= 2:
        return Tree(parent_label, children)

    # Right-factor from right to left using left-sibling history of length up to h.
    history_labels = [c.label() for c in children]
    current: Tree = Tree("", [])  # placeholder overwritten below

    # Last two children form the deepest binary node.
    last_idx = len(children) - 2
    if h == 0:
        hist_slice: List[str] = []
    elif math.isinf(h):
        hist_slice = history_labels[:last_idx]
    else:
        hist_slice = history_labels[max(0, last_idx - int(h)) : last_idx]
    deepest_label = f"{parent_label}|<{'-'.join(hist_slice)}>"
    current = Tree(deepest_label, [children[-2], children[-1]])

    for idx in range(len(children) - 3, 0, -1):
        if h == 0:
            hist_slice = []
        elif math.isinf(h):
            hist_slice = history_labels[:idx]
        else:
            hist_slice = history_labels[max(0, idx - int(h)) : idx]
        inter_label = f"{parent_label}|<{'-'.join(hist_slice)}>"
        current = Tree(inter_label, [children[idx], current])

    return Tree(parent_label, [children[0], current])


def to_cnf(tree: Tree, h: float = math.inf, v: int = 1) -> Tree:
    """Convert a cleaned Penn-style Tree into strict Chomsky Normal Form."""
    annotated = parent_annotate(tree, v=v)
    collapsed = collapse_unary(annotated)
    return binarize_tree(collapsed, h=h)


def unbinarize_tree(tree: Tree) -> Tree:
    """Invert right-factored binarization by splicing intermediate |<...> nodes."""
    if isinstance(tree, str):
        return tree
    if is_preterminal(tree):
        return Tree(tree.label(), [tree[0]])

    new_children: List[Union[Tree, str]] = []
    for child in tree:
        if isinstance(child, Tree):
            unchild = unbinarize_tree(child)
            if is_binarized_label(unchild.label()):
                new_children.extend(list(unchild))
            else:
                new_children.append(unchild)
        else:
            new_children.append(child)
    return Tree(tree.label(), new_children)


def uncollapse_unary(tree: Tree) -> Tree:
    """Invert unary chain collapse (A+B+C) and strip any parent annotations (^P)."""
    if isinstance(tree, str):
        return tree
    if is_preterminal(tree):
        parts = [strip_parent_annotation(p) for p in tree.label().split("+")]
        node: Tree = Tree(parts[-1], [tree[0]])
        for p in reversed(parts[:-1]):
            node = Tree(p, [node])
        return node

    children = [uncollapse_unary(c) if isinstance(c, Tree) else c for c in tree]
    parts = [strip_parent_annotation(p) for p in tree.label().split("+")]
    node = Tree(parts[-1], children)
    for p in reversed(parts[:-1]):
        node = Tree(p, [node])
    return node


def from_cnf(cnf_tree: Tree) -> Tree:
    """Exact inverse of to_cnf: un-binarize, un-collapse unary chains, strip annotations."""
    unbin = unbinarize_tree(cnf_tree)
    return uncollapse_unary(unbin)


def verify_cnf_invariants(tree: Tree) -> bool:
    """Verify every production in tree is strictly binary (A -> B C) or lexical (A -> word)."""
    if is_preterminal(tree):
        return isinstance(tree[0], str)
    if len(tree) != 2:
        return False
    return all(isinstance(c, Tree) and verify_cnf_invariants(c) for c in tree)


def save_cnf_examples(
    trees: List[Tree],
    output_path: Path,
    num_examples: int = 5,
    h: float = math.inf,
) -> None:
    """Select representative trees and save before/after CNF examples to text file."""
    selected: List[Tree] = []
    for t in trees:
        length = len(t.leaves())
        if 6 <= length <= 14:
            cnf_t = to_cnf(t, h=h, v=1)
            cnf_str = str(cnf_t)
            if "+" in cnf_str and "|<" in cnf_str:
                selected.append(t)
                if len(selected) >= num_examples:
                    break
    if len(selected) < num_examples:
        for t in trees:
            if t not in selected:
                selected.append(t)
                if len(selected) >= num_examples:
                    break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for idx, orig in enumerate(selected, start=1):
        cnf_t = to_cnf(orig, h=h, v=1)
        restored = from_cnf(cnf_t)
        assert restored == orig, f"Roundtrip mismatch on example {idx}"
        lines.append(f"=== Example {idx} (length={len(orig.leaves())}) ===")
        lines.append("BEFORE (Cleaned Penn Tree):")
        lines.append(orig.pformat(margin=80))
        lines.append("")
        lines.append(f"AFTER (CNF, h={'inf' if math.isinf(h) else h}, v=1):")
        lines.append(cnf_t.pformat(margin=80))
        lines.append("")
        lines.append(f"ROUNDTRIP EXACT MATCH: {restored == orig}")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
