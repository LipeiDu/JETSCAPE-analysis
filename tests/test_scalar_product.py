"""Tests for the scalar-product estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from jetscape_analysis.analysis.utils import scalar_product as sp

ETA_EDGES = np.linspace(-5.2, 5.2, 105)
WINDOW = (3.2, 4.9)
PT_EDGES = np.array([5.0, 10.0, 20.0, 40.0])
N_HARMONICS = 4
HARMONIC = 2


def _sample_phi(rng: np.random.Generator, n: int, v2: float, psi: float) -> np.ndarray:
    """Sample phi from 1 + 2 v2 cos(2 (phi - psi)) by rejection."""
    out = np.empty(0)
    while out.size < n:
        phi = rng.uniform(-np.pi, np.pi, 2 * n)
        keep = rng.uniform(0, 1 + 2 * v2, phi.size) < 1 + 2 * v2 * np.cos(2 * (phi - psi))
        out = np.concatenate([out, phi[keep]])
    return out[:n]


def _toy(
    seed: int, n_events: int, v2_ref: float, v2_hard: float, oversampling: int = 1
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Reduced soft arrays and hard particles for a toy with a common event plane."""
    rng = np.random.default_rng(seed)
    n_eta = ETA_EDGES.size - 1
    count = np.zeros((n_events, n_eta))
    q_cos = np.zeros((n_events, N_HARMONICS, n_eta))
    q_sin = np.zeros((n_events, N_HARMONICS, n_eta))
    hard = []
    for i in range(n_events):
        psi = rng.uniform(-np.pi, np.pi)
        for lo, hi in ((-4.9, -3.2), (3.2, 4.9)):
            m = rng.poisson(300 * oversampling)
            eta = rng.uniform(lo, hi, m)
            phi = _sample_phi(rng, m, v2_ref, psi)
            cell = np.digitize(eta, ETA_EDGES) - 1
            np.add.at(count[i], cell, 1)
            for n in range(1, N_HARMONICS + 1):
                np.add.at(q_cos[i, n - 1], cell, np.cos(n * phi))
                np.add.at(q_sin[i, n - 1], cell, np.sin(n * phi))
        n_hard = 40
        hard.append(
            {
                "pt": rng.uniform(5, 40, n_hard),
                "eta": rng.uniform(-2.5, 2.5, n_hard),
                "phi": _sample_phi(rng, n_hard, v2_hard, psi),
                "weight": rng.lognormal(0.0, 1.0),
            }
        )
    soft = {"count": count, "q_cos": q_cos, "q_sin": q_sin, "oversampling": np.full(n_events, oversampling)}
    return soft, hard


def _accumulate(
    soft: dict[str, np.ndarray], hard: list[dict[str, Any]], normalization: sp.Normalization, events: slice
) -> dict[str, Any]:
    """Fill the additive accumulators the analyzer and histogrammer would produce."""
    masks = sp.window_masks(ETA_EDGES, WINDOW)
    ref = sp.reference_vectors(
        soft["count"][events],
        soft["q_cos"][events],
        soft["q_sin"][events],
        soft["oversampling"][events],
        masks,
        HARMONIC,
        normalization,
    )
    n_bins = PT_EDGES.size - 1
    acc: dict[str, Any] = {k: np.zeros(n_bins) for k in ("num", "num2", "yld", "yld2")}
    product = ref.product()
    acc["ref_sum"] = float(np.sum(product[ref.valid]))
    acc["ref_sum2"] = float(np.sum(product[ref.valid] ** 2))
    acc["n_ref"] = float(np.sum(ref.valid))
    for j, event in enumerate(hard[events]):
        if not ref.valid[j]:
            continue
        terms = sp.particle_terms(event["phi"], event["eta"], ref.q_a[j], ref.q_b[j], HARMONIC)
        w = event["weight"]
        b = np.digitize(event["pt"], PT_EDGES) - 1
        np.add.at(acc["num"], b, w * terms)
        np.add.at(acc["num2"], b, (w * terms) ** 2)
        np.add.at(acc["yld"], b, w)
        np.add.at(acc["yld2"], b, w**2)
    return acc


def _finalize(acc: dict[str, Any]) -> sp.SPResult:
    return sp.finalize(acc["num"], acc["num2"], acc["yld"], acc["yld2"], acc["ref_sum"], acc["ref_sum2"], acc["n_ref"])


def test_window_masks() -> None:
    mask_a, mask_b = sp.window_masks(ETA_EDGES, WINDOW)
    assert mask_a.sum() == mask_b.sum() == 17
    np.testing.assert_array_equal(mask_a, mask_b[::-1])
    centers = 0.5 * (ETA_EDGES[:-1] + ETA_EDGES[1:])
    assert np.all((centers[mask_b] > 3.2) & (centers[mask_b] < 4.9))
    with pytest.raises(ValueError, match="not a Qn grid cell edge"):
        sp.window_masks(ETA_EDGES, (3.25, 4.9))
    with pytest.raises(ValueError, match="0 <= lo < hi"):
        sp.window_masks(ETA_EDGES, (4.9, 3.2))


def test_particle_terms_use_opposite_side() -> None:
    q_a, q_b = 0.1 + 0.0j, 0.0 + 0.1j
    terms = sp.particle_terms(np.array([0.0, 0.0]), np.array([1.0, -1.0]), q_a, q_b, harmonic=2)
    # eta >= 0 pairs with A: Re(1 * 0.1) ; eta < 0 pairs with B: Re(1 * -0.1i) = 0
    np.testing.assert_allclose(terms, [0.1, 0.0], atol=1e-15)


@pytest.mark.parametrize("normalization", ["count", "none"])
def test_toy_recovers_v2(normalization: sp.Normalization) -> None:
    v2_hard = 0.05
    soft, hard = _toy(seed=1, n_events=3000, v2_ref=0.08, v2_hard=v2_hard)
    result = _finalize(_accumulate(soft, hard, normalization, slice(None)))
    pulls = (result.value - v2_hard) / result.error
    assert np.all(np.isfinite(result.value))
    assert np.all(np.abs(pulls) < 4), pulls
    # The reference measures v2_ref^2 when normalized by the multiplicity.
    if normalization == "count":
        assert result.reference == pytest.approx(0.08**2, rel=0.1)


@pytest.mark.parametrize("normalization", ["count", "none"])
def test_split_and_merge_equals_single_pass(normalization: sp.Normalization) -> None:
    soft, hard = _toy(seed=2, n_events=200, v2_ref=0.08, v2_hard=0.05)
    full = _accumulate(soft, hard, normalization, slice(None))
    parts = [_accumulate(soft, hard, normalization, s) for s in (slice(0, 73), slice(73, None))]
    merged = {k: parts[0][k] + parts[1][k] for k in full}
    for k in full:
        np.testing.assert_allclose(merged[k], full[k], rtol=1e-12)
    a, b = _finalize(full), _finalize(merged)
    np.testing.assert_allclose(a.value, b.value, rtol=1e-12)
    np.testing.assert_allclose(a.error, b.error, rtol=1e-12)


@pytest.mark.parametrize("normalization", ["count", "none"])
def test_oversampling_cancels(normalization: sp.Normalization) -> None:
    soft, hard = _toy(seed=3, n_events=100, v2_ref=0.08, v2_hard=0.05)
    k = 3
    scaled = {
        "count": soft["count"] * k,
        "q_cos": soft["q_cos"] * k,
        "q_sin": soft["q_sin"] * k,
        "oversampling": soft["oversampling"] * k,
    }
    a = _finalize(_accumulate(soft, hard, normalization, slice(None)))
    b = _finalize(_accumulate(scaled, hard, normalization, slice(None)))
    np.testing.assert_allclose(b.value, a.value, rtol=1e-12)
    assert b.reference == pytest.approx(a.reference, rel=1e-12)


def test_holes_subtracted_from_numerator_and_yield() -> None:
    soft, hard = _toy(seed=4, n_events=100, v2_ref=0.08, v2_hard=0.05)
    acc = _accumulate(soft, hard, "count", slice(None))
    base = _finalize(acc)
    # Add the same extra contribution to the signal and to the holes: the subtracted result is unchanged.
    extra_num, extra_yld = np.array([0.3, -0.2, 0.1]), np.array([5.0, 2.0, 1.0])
    with_holes = sp.finalize(
        acc["num"] + extra_num,
        acc["num2"],
        acc["yld"] + extra_yld,
        acc["yld2"],
        acc["ref_sum"],
        acc["ref_sum2"],
        acc["n_ref"],
        numerator_holes=extra_num,
        numerator_holes_sumw2=np.zeros(3),
        yield_holes=extra_yld,
        yield_holes_sumw2=np.zeros(3),
    )
    np.testing.assert_allclose(with_holes.value, base.value, rtol=1e-12)


def test_undefined_bins_and_references() -> None:
    zeros = np.zeros(2)
    result = sp.finalize(np.array([1.0, 0.0]), zeros, np.array([10.0, 0.0]), zeros, 0.04, 0.0016, 1.0)
    assert result.value[0] == pytest.approx(0.1 / 0.2)
    assert np.isnan(result.value[1])
    assert np.all(np.isnan(sp.finalize(zeros, zeros, np.ones(2), zeros, -0.1, 0.01, 1.0).value))
    assert np.all(np.isnan(sp.finalize(zeros, zeros, np.ones(2), zeros, 0.0, 0.0, 0.0).value))


def test_empty_window_marks_event_invalid() -> None:
    n_eta = ETA_EDGES.size - 1
    count = np.zeros((1, n_eta))
    q = np.zeros((1, N_HARMONICS, n_eta))
    ref = sp.reference_vectors(
        count, q, q, np.ones(1), sp.window_masks(ETA_EDGES, WINDOW), HARMONIC, normalization="count"
    )
    assert not ref.valid[0]
    assert np.isnan(ref.product()[0])
