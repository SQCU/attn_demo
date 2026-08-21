"""Sheaf combination over enriched graph sections.

The objects are sections of a graph: a REGION (node ids of one of the
project's graph data structures — pygraph, VIR, a TRT plan leg) together
with FEATURES on its interface values (typed enrichments: TIR types,
dims/dtypes, layout parity, dtype rungs, cost parameters — any nested
term over atoms and variables). The combination function is gluing:
two sections combine along their shared interface when the feature
terms UNIFY (union-find over variables, structural descent — the same
inference discipline the vine mirror uses for its typed slots); where
unification fails, the failure point is returned as a computed
obstruction (a cocycle datum: which value, which path into the terms,
which two irreconcilable subterms). ``sheafify`` iterates pairwise
combination over a cover to fixpoint — the maximal glued sections and
the complete obstruction set. Nothing here matches names of ops or
models; boundaries and failures are computed from the terms alone.

Enrichment is parametric: callers supply the terms; an optional
``classify`` maps an obstruction to a caller vocabulary (e.g. capacity
pricing from byte parameters). The combiner is total — every pair
yields either a glued section or an obstruction, never a decline.
"""

from __future__ import annotations

from typing import NamedTuple


class Var(NamedTuple):
    """A unification variable inside a feature term."""

    id: str


class Section(NamedTuple):
    """One section: a region of a graph with enriched interface."""

    region: frozenset            # node ids of the base graph
    features: dict               # value id -> feature term
    provider: str                # which leg supplied this section
    params: dict                 # scalar parameters (costs, bytes, rungs)


class Obstruction(NamedTuple):
    """A computed gluing failure — the cocycle datum."""

    left_provider: str
    right_provider: str
    value: str                   # interface value id where gluing failed
    path: tuple                  # descent path into the feature terms
    left_term: object
    right_term: object
    kind: str                    # caller vocabulary via classify, else "mismatch"


def _find(subst: dict, term):
    """Resolve a term through the substitution (union-find find)."""

    while isinstance(term, Var) and term.id in subst:
        term = subst[term.id]
    return term


def unify(left, right, subst: dict, path: tuple = ()) -> tuple:
    """Structural unification: ``(subst', None)`` or ``(None, (path, l, r))``.

    Terms are atoms (str/int/float/bool/None), Vars, tuples, or dicts
    (sorted-key descent). The substitution is threaded functionally —
    callers keep the returned dict.
    """

    left, right = _find(subst, left), _find(subst, right)
    if isinstance(left, Var):
        out = dict(subst)
        out[left.id] = right
        return out, None
    if isinstance(right, Var):
        out = dict(subst)
        out[right.id] = left
        return out, None
    if isinstance(left, tuple) and isinstance(right, tuple):
        if len(left) != len(right):
            return None, (path, left, right)
        for position, (l, r) in enumerate(zip(left, right)):
            subst, clash = unify(l, r, subst, path + (position,))
            if clash is not None:
                return None, clash
        return subst, None
    if isinstance(left, dict) and isinstance(right, dict):
        if sorted(left) != sorted(right):
            return None, (path, sorted(left), sorted(right))
        for key in sorted(left):
            subst, clash = unify(left[key], right[key], subst, path + (key,))
            if clash is not None:
                return None, clash
        return subst, None
    if left == right:
        return subst, None
    return None, (path, left, right)


def combine(a: Section, b: Section, classify=None) -> tuple:
    """The combination function: ``(glued_section, None)`` or
    ``(None, obstruction)``.

    Sections combine over their SHARED interface values: every value id
    present in both feature maps must unify. On success the glue is the
    union region, the merged (substituted) feature map, the provider
    composition, and summed params. On failure the obstruction carries
    the exact value and descent path — classified into the caller's
    vocabulary when ``classify`` is given.
    """

    shared = sorted(set(a.features) & set(b.features))
    subst: dict = {}
    for value in shared:
        subst, clash = unify(a.features[value], b.features[value], subst)
        if clash is not None:
            path, left_term, right_term = clash
            kind = classify(value, path, left_term, right_term, a, b) if classify else "mismatch"
            return None, Obstruction(a.provider, b.provider, value, path,
                                     left_term, right_term, kind)
    features = {}
    for source in (a.features, b.features):
        for value, term in source.items():
            features[value] = _resolve_deep(subst, term)
    params = dict(a.params)
    for key, value in b.params.items():
        params[key] = params.get(key, 0) + value if isinstance(value, (int, float)) else value
    provider = a.provider if a.provider == b.provider else f"{a.provider}+{b.provider}"
    return Section(a.region | b.region, features, provider, params), None


def _resolve_deep(subst: dict, term):
    term = _find(subst, term)
    if isinstance(term, tuple):
        return tuple(_resolve_deep(subst, t) for t in term)
    if isinstance(term, dict):
        return {k: _resolve_deep(subst, v) for k, v in term.items()}
    return term


def sheafify(sections: list, adjacent, classify=None) -> tuple:
    """Iterate combination over a cover to FIXPOINT.

    ``adjacent(s, t) -> bool`` says two sections share a gluable
    boundary (e.g. a dataflow edge between their regions). Round-robin
    pairwise combination until no pair glues; deterministic order (by
    smallest region element). Returns ``(glued_sections, obstructions)``
    — the maximal sections and every distinct obstruction computed on
    the way. Total: every adjacency is either glued or obstructed.
    """

    work = list(sections)
    obstructions: dict = {}
    changed = True
    while changed:
        changed = False
        work.sort(key=lambda s: min(s.region) if s.region else "")
        for i in range(len(work)):
            merged = None
            for j in range(i + 1, len(work)):
                a, b = work[i], work[j]
                if not adjacent(a, b):
                    continue
                glued, obstruction = combine(a, b, classify)
                if glued is not None:
                    merged = (i, j, glued)
                    break
                key = (obstruction.value, obstruction.path,
                       str(obstruction.left_term), str(obstruction.right_term))
                obstructions[key] = obstruction
            if merged is not None:
                i_index, j_index, glued = merged
                work = [s for k, s in enumerate(work) if k not in (i_index, j_index)]
                work.append(glued)
                changed = True
                break
    return work, list(obstructions.values())
