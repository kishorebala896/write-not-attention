"""A tiny synthetic version of WriteAlign-style context compression.

The setup, stripped down: a long document is a pile of sentences. A reader
model attends to some of them, and each attention head also *writes* a vector
into the residual stream. The question is which sentences to keep when you
have to compress the document down to a token budget.

Attention weight says where the model looked. It does not say what got
written, or whether what got written had anything to do with the answer the
model is about to produce. WriteAlign (arXiv:2612.48986) scores a sentence by
projecting its writes onto the gradient of the most likely next token, and
summing the absolute projections across heads/layers so opposite-signed
contributions don't cancel each other out.

Here the "model" is synthetic so I know exactly which sentences are evidence
and can score the selectors against ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Document:
    attention: np.ndarray  # (n_sentences,) mean attention weight
    writes: np.ndarray  # (n_sentences, n_heads, d) write vectors
    gradient: np.ndarray  # (d,) d log p(next token) / d hidden
    is_evidence: np.ndarray  # (n_sentences,) bool, ground truth
    token_cost: np.ndarray  # (n_sentences,) sentence length in tokens
    kind: np.ndarray  # (n_sentences,) str label, for poking at failures


def _unit(rng: np.random.Generator, d: int) -> np.ndarray:
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def _orthogonal_unit(rng: np.random.Generator, g: np.ndarray) -> np.ndarray:
    v = rng.standard_normal(len(g))
    v = v - (v @ g) * g
    return v / np.linalg.norm(v)


def generate_document(
    rng: np.random.Generator,
    n_sentences: int = 120,
    n_evidence: int = 12,
    n_heads: int = 8,
    d: int = 8,
    sign_flip_prob: float = 0.5,
    distractor_attention: float = 2.0,
) -> Document:
    """Build one document with known evidence sentences.

    Four kinds of sentence:
      evidence   -- writes line up with the prediction gradient (either sign,
                    per head), attention is unremarkable
      distractor -- the model stares at it and it writes a LOT, but what it
                    writes is orthogonal to the prediction (a vivid but
                    irrelevant aside)
      echo       -- restates the question, so it is somewhat aligned and
                    gets attention, but carries no actual evidence
      filler     -- small writes, low attention, nothing going on
    """
    g = _unit(rng, d)
    n_distractor = 20
    n_echo = 18
    kinds = (
        ["evidence"] * n_evidence
        + ["distractor"] * n_distractor
        + ["echo"] * n_echo
        + ["filler"] * (n_sentences - n_evidence - n_distractor - n_echo)
    )
    rng.shuffle(kinds)
    kind = np.array(kinds)

    attention = np.empty(n_sentences)
    writes = np.empty((n_sentences, n_heads, d))

    for i, k in enumerate(kind):
        if k == "evidence":
            # this is the part that actually matters: the write points along
            # the gradient, but each head picks its own sign
            strength = rng.uniform(0.3, 1.0)
            signs = np.where(rng.random(n_heads) < sign_flip_prob, -1.0, 1.0)
            noise = rng.standard_normal((n_heads, d)) * 0.32
            writes[i] = signs[:, None] * strength * g + noise
            attention[i] = rng.lognormal(mean=-0.1, sigma=0.6)
        elif k == "distractor":
            u = _orthogonal_unit(rng, g)
            strength = rng.uniform(1.1, 1.7)
            writes[i] = strength * u + rng.standard_normal((n_heads, d)) * 0.25
            attention[i] = distractor_attention * rng.lognormal(mean=0.0, sigma=0.4)
        elif k == "echo":
            strength = rng.uniform(0.35, 0.7)
            signs = np.where(rng.random(n_heads) < sign_flip_prob, -1.0, 1.0)
            writes[i] = signs[:, None] * strength * g + rng.standard_normal((n_heads, d)) * 0.32
            attention[i] = 1.6 * rng.lognormal(mean=0.0, sigma=0.4)
        else:  # filler
            writes[i] = rng.standard_normal((n_heads, d)) * 0.3
            attention[i] = rng.lognormal(mean=-0.9, sigma=0.45)

    token_cost = rng.integers(18, 55, size=n_sentences)
    return Document(
        attention=attention,
        writes=writes,
        gradient=g,
        is_evidence=(kind == "evidence"),
        token_cost=token_cost,
        kind=kind,
    )


# --- the selectors being compared -------------------------------------------


def score_attention(doc: Document) -> np.ndarray:
    return doc.attention


def score_write_norm(doc: Document) -> np.ndarray:
    """How much the sentence writes, ignoring direction."""
    return np.linalg.norm(doc.writes, axis=2).mean(axis=1)


def score_signed_projection(doc: Document) -> np.ndarray:
    """Projection onto the gradient, summed with sign. Heads cancel."""
    return (doc.writes @ doc.gradient).mean(axis=1)


def score_abs_projection(doc: Document) -> np.ndarray:
    """WriteAlign's trick: absolute projection per head, then sum."""
    return np.abs(doc.writes @ doc.gradient).mean(axis=1)


SELECTORS = {
    "attention": score_attention,
    "write norm": score_write_norm,
    "signed proj": score_signed_projection,
    "abs proj (WriteAlign)": score_abs_projection,
}


def select_under_budget(scores: np.ndarray, token_cost: np.ndarray, budget: int) -> np.ndarray:
    """Greedy by score, skipping sentences that no longer fit."""
    order = np.argsort(-scores)
    kept = np.zeros(len(scores), dtype=bool)
    spent = 0
    for idx in order:
        if spent + token_cost[idx] <= budget:
            kept[idx] = True
            spent += int(token_cost[idx])
    return kept


def evidence_recall(kept: np.ndarray, doc: Document) -> float:
    return float((kept & doc.is_evidence).sum() / doc.is_evidence.sum())


def run_budget_sweep(
    n_docs: int = 200,
    budget_fractions: tuple[float, ...] = (0.10, 0.20, 0.30),
    seed: int = 0,
    **gen_kwargs,
) -> dict[float, dict[str, float]]:
    """Mean evidence recall per selector at each budget fraction."""
    rng = np.random.default_rng(seed)
    totals: dict[float, dict[str, float]] = {
        f: {name: 0.0 for name in SELECTORS} for f in budget_fractions
    }
    totals_oracle = {f: 0.0 for f in budget_fractions}
    for _ in range(n_docs):
        doc = generate_document(rng, **gen_kwargs)
        total_tokens = int(doc.token_cost.sum())
        # oracle: evidence first, then anything
        oracle_scores = doc.is_evidence.astype(float) + rng.random(len(doc.kind)) * 0.01
        for f in budget_fractions:
            budget = int(total_tokens * f)
            for name, fn in SELECTORS.items():
                kept = select_under_budget(fn(doc), doc.token_cost, budget)
                totals[f][name] += evidence_recall(kept, doc) / n_docs
            kept = select_under_budget(oracle_scores, doc.token_cost, budget)
            totals_oracle[f] += evidence_recall(kept, doc) / n_docs
    for f in budget_fractions:
        totals[f]["oracle"] = totals_oracle[f]
    return totals
