import numpy as np

from write_not_attention import (
    generate_document,
    run_budget_sweep,
    score_abs_projection,
    score_signed_projection,
    select_under_budget,
)


def test_document_shapes_and_evidence_count():
    doc = generate_document(np.random.default_rng(1))
    assert doc.attention.shape == (120,)
    assert doc.writes.shape == (120, 8, 8)
    assert doc.is_evidence.sum() == 12
    assert np.isclose(np.linalg.norm(doc.gradient), 1.0)


def test_selection_respects_budget():
    doc = generate_document(np.random.default_rng(2))
    kept = select_under_budget(score_abs_projection(doc), doc.token_cost, 500)
    assert doc.token_cost[kept].sum() <= 500
    assert kept.sum() > 0


def test_abs_projection_beats_attention_at_tight_budget():
    results = run_budget_sweep(n_docs=60, budget_fractions=(0.10,))
    row = results[0.10]
    assert row["abs proj (WriteAlign)"] > row["attention"] + 0.2


def test_sign_flips_hurt_signed_but_not_abs():
    mixed = run_budget_sweep(n_docs=60, budget_fractions=(0.20,))[0.20]
    aligned = run_budget_sweep(
        n_docs=60, budget_fractions=(0.20,), sign_flip_prob=0.0
    )[0.20]
    # signed projection recovers when heads stop cancelling each other
    assert aligned["signed proj"] > mixed["signed proj"] + 0.2
    # abs projection barely notices the difference
    assert abs(aligned["abs proj (WriteAlign)"] - mixed["abs proj (WriteAlign)"]) < 0.05


def test_oracle_is_an_upper_bound():
    results = run_budget_sweep(n_docs=40)
    for row in results.values():
        for name, value in row.items():
            if name != "oracle":
                assert value <= row["oracle"] + 1e-9


def test_scores_are_finite():
    doc = generate_document(np.random.default_rng(3))
    assert np.all(np.isfinite(score_signed_projection(doc)))
    assert np.all(score_abs_projection(doc) >= 0)
