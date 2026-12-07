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


@pytest.mark.parametrize("normalization", ["count", "none", "unit"])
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


@pytest.mark.parametrize("normalization", ["count", "none", "unit"])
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


@pytest.mark.parametrize("normalization", ["count", "none", "unit"])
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


def test_hydro_index_and_groups() -> None:
    assert [sp.hydro_index(e, 3) for e in range(1, 8)] == [0, 0, 0, 1, 1, 1, 2]
    with pytest.raises(ValueError, match="positive"):
        sp.hydro_index(1, 0)
    groups = [sp.jackknife_group("Run0005_0001", h) for h in range(2000)]
    assert groups == [sp.jackknife_group("Run0005_0001", h) for h in range(2000)]
    assert min(groups) == 0
    assert max(groups) == sp.N_JACKKNIFE_GROUPS - 1
    assert np.bincount(groups).min() > 2000 / sp.N_JACKKNIFE_GROUPS / 2
    assert sp.jackknife_group("Run0005_0001", 0) != sp.jackknife_group("Run0005_0002", 0) or sp.jackknife_group(
        "Run0005_0001", 1
    ) != sp.jackknife_group("Run0005_0002", 1)


def _hydro_toy(
    seed: int, n_hydros: int, events_per_hydro: int, v2_hard_spread: float, weighted: bool = True
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-event accumulators for events grouped into hydros.

    Each hydro has its own event plane and hard v2 (mean 0.05, spread ``v2_hard_spread``), so events of one
    hydro are correlated when the spread is non-zero. Each event has an independent soft sample.
    Returns per-event accumulators (num, yld, num_holes, yld_holes of shape (n_events, n_bins); ref of shape
    (n_events,)) and the hydro index of each event.
    """
    rng = np.random.default_rng(seed)
    n_bins = PT_EDGES.size - 1
    n_events = n_hydros * events_per_hydro
    out = {k: np.zeros((n_events, n_bins)) for k in ("num", "yld", "num_holes", "yld_holes")}
    out["ref"] = np.zeros(n_events)
    hydro = np.repeat(np.arange(n_hydros), events_per_hydro)
    v2_ref = 0.08
    for h in range(n_hydros):
        psi = rng.uniform(-np.pi, np.pi)
        v2_hard = 0.05 + v2_hard_spread * rng.standard_normal()
        for i in np.flatnonzero(hydro == h):
            q_a, q_b = (v2_ref * np.exp(2j * psi) + 0.03 * (rng.standard_normal(2) @ [1, 1j]) for _ in range(2))
            out["ref"][i] = (q_a * np.conj(q_b)).real
            w = rng.lognormal(0.0, 1.0) if weighted else 1.0
            for key, n_particles in (("", 300), ("_holes", 30)):
                pt = rng.uniform(5, 40, n_particles)
                eta = rng.uniform(-2.5, 2.5, n_particles)
                phi = _sample_phi(rng, n_particles, v2_hard, psi)
                terms = sp.particle_terms(phi, eta, q_a, q_b, HARMONIC)
                b = np.digitize(pt, PT_EDGES) - 1
                np.add.at(out[f"num{key}"][i], b, w * terms)
                np.add.at(out[f"yld{key}"][i], b, w)
    return out, hydro


def _group_sums(per_event: dict[str, np.ndarray], groups: np.ndarray, n_groups: int) -> dict[str, np.ndarray]:
    sums = {}
    for key in ("num", "yld", "num_holes", "yld_holes"):
        sums[key] = np.zeros((n_groups, per_event[key].shape[1]))
        np.add.at(sums[key], groups, per_event[key])
    sums["ref"] = np.zeros((n_groups, 3))
    np.add.at(
        sums["ref"], groups, np.column_stack([per_event["ref"], per_event["ref"] ** 2, np.ones_like(per_event["ref"])])
    )
    return sums


def test_jackknife_matches_brute_force_leave_one_out() -> None:
    per_event, hydro = _hydro_toy(seed=11, n_hydros=12, events_per_hydro=4, v2_hard_spread=0.02)
    groups = np.array([sp.jackknife_group("RunTest", h, n_groups=5) for h in hydro])
    sums = _group_sums(per_event, groups, n_groups=5)
    result = sp.jackknife(sums["num"], sums["yld"], sums["ref"], sums["num_holes"], sums["yld_holes"])

    def full(mask: np.ndarray) -> np.ndarray:
        num = per_event["num"][mask].sum(axis=0) - per_event["num_holes"][mask].sum(axis=0)
        yld = per_event["yld"][mask].sum(axis=0) - per_event["yld_holes"][mask].sum(axis=0)
        return num / yld / np.sqrt(per_event["ref"][mask].mean())

    filled = np.unique(groups)
    leave_out = np.array([full(groups != g) for g in filled])
    g = filled.size
    expected_error = np.sqrt((g - 1) / g * np.sum((leave_out - leave_out.mean(axis=0)) ** 2, axis=0))
    assert result.n_groups == g
    np.testing.assert_allclose(result.value, full(np.ones_like(groups, dtype=bool)), rtol=1e-12)
    np.testing.assert_allclose(result.error, expected_error, rtol=1e-10)
    # The full-sample value agrees with finalize.
    final = sp.finalize(
        sums["num"].sum(axis=0),
        np.zeros(PT_EDGES.size - 1),
        sums["yld"].sum(axis=0),
        np.zeros(PT_EDGES.size - 1),
        *sums["ref"].sum(axis=0),
        sums["num_holes"].sum(axis=0),
        None,
        sums["yld_holes"].sum(axis=0),
        None,
    )
    np.testing.assert_allclose(result.value, final.value, rtol=1e-12)


def test_jackknife_sees_hydro_correlations() -> None:
    """Independent events: jackknife ~ first-order error. Correlated within hydros: jackknife is larger."""

    def errors(spread: float, events_per_hydro: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        per_event, hydro = _hydro_toy(
            seed,
            n_hydros=400 // events_per_hydro,
            events_per_hydro=events_per_hydro,
            v2_hard_spread=spread,
            weighted=False,
        )
        groups = np.array([sp.jackknife_group(f"Run{seed}", h) for h in hydro])
        sums = _group_sums(per_event, groups, sp.N_JACKKNIFE_GROUPS)
        jk = sp.jackknife(sums["num"], sums["yld"], sums["ref"])
        return jk.error, jk.value

    independent = np.concatenate([errors(0.0, 1, seed)[0] for seed in range(3)])
    correlated = np.concatenate([errors(0.05, 40, seed)[0] for seed in range(3)])
    assert np.all(np.isfinite(independent))
    assert np.all(np.isfinite(correlated))
    assert np.mean(correlated) > 2 * np.mean(independent)


def test_jackknife_undefined_cases() -> None:
    n_bins = 2
    num = np.ones((3, n_bins))
    yld = np.ones((3, n_bins))
    ref = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    single = sp.jackknife(num, yld, ref)
    assert single.n_groups == 1
    assert np.all(np.isnan(single.error))
    np.testing.assert_allclose(single.value, [1.0, 1.0])
    # A bin filled by one group only: leaving it out empties the bin, so its error is undefined.
    yld = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    num = yld.copy()
    ref = np.array([[1.0, 1.0, 1.0]] * 3)
    partial = sp.jackknife(num, yld, ref)
    assert np.isnan(partial.error[0])
    assert np.isfinite(partial.error[1])
    with pytest.raises(ValueError, match="shapes"):
        sp.jackknife(num, yld, ref[:2])


def test_cell_weights() -> None:
    weights = sp.cell_weights(ETA_EDGES, 0.75)
    centers = 0.5 * (ETA_EDGES[:-1] + ETA_EDGES[1:])
    np.testing.assert_allclose(weights[np.abs(centers) < 0.7], 1.0)
    np.testing.assert_allclose(weights[(np.abs(centers) > 0.7) & (np.abs(centers) < 0.8)], 0.5)
    np.testing.assert_allclose(weights[np.abs(centers) > 0.8], 0.0)
    assert weights.sum() == pytest.approx(15.0)  # 1.5 units of eta / 0.1
    np.testing.assert_allclose(sp.cell_weights(ETA_EDGES, 0.8), (np.abs(centers) < 0.8).astype(float))
    with pytest.raises(ValueError, match="positive"):
        sp.cell_weights(ETA_EDGES, 0.0)


def test_tracker_vectors_from_cells() -> None:
    n_eta = ETA_EDGES.size - 1
    count = np.zeros((2, n_eta))
    q_cos = np.zeros((2, N_HARMONICS, n_eta))
    q_sin = np.zeros((2, N_HARMONICS, n_eta))
    centers = 0.5 * (ETA_EDGES[:-1] + ETA_EDGES[1:])
    inner, edge = np.argmin(np.abs(centers - 0.05)), np.argmin(np.abs(centers - 0.75))
    count[0, [inner, edge]] = [4.0, 2.0]
    q_cos[0, 1, [inner, edge]] = [2.0, 1.0]
    q_sin[0, 1, [inner, edge]] = [-1.0, 3.0]
    weights = sp.cell_weights(ETA_EDGES, 0.75)
    q_c, valid = sp.tracker_vectors(count, q_cos, q_sin, np.array([2, 2]), weights, HARMONIC, "none")
    np.testing.assert_array_equal(valid, [True, False])
    assert q_c[0] == pytest.approx((2.0 - 1j + 0.5 * (1.0 + 3j)) / 2)
    q_c, _ = sp.tracker_vectors(count, q_cos, q_sin, np.array([2, 2]), weights, HARMONIC, "count")
    assert q_c[0] == pytest.approx((2.0 - 1j + 0.5 * (1.0 + 3j)) / 5.0)


def _three_subevent_toy(seed: int, n_events: int, v2_hard: float) -> dict[str, np.ndarray]:
    """Per-event accumulators with unequal forward resolutions (window a has 4x the multiplicity of b)."""
    rng = np.random.default_rng(seed)
    n_bins = PT_EDGES.size - 1
    out = {k: np.zeros((n_events, n_bins)) for k in ("num", "neg", "yld", "num2", "neg2", "yld2")}
    for k in ("ab", "ac", "bc", "two"):
        out[k] = np.zeros(n_events)
    v_ref, mult = {"a": 0.10, "b": 0.10, "c": 0.06}, {"a": 2000, "b": 500, "c": 1500}
    for i in range(n_events):
        psi = rng.uniform(-np.pi, np.pi)
        q = {}
        for name in "abc":
            m = mult[name]
            noise = np.sqrt(m / 2) * (rng.standard_normal() + 1j * rng.standard_normal())
            q[name] = v_ref[name] * m * np.exp(2j * psi) + noise
        out["ab"][i] = (q["a"] * np.conj(q["b"])).real
        out["ac"][i] = (q["a"] * np.conj(q["c"])).real
        out["bc"][i] = (q["b"] * np.conj(q["c"])).real
        n_hard = 60
        pt = rng.uniform(5, 40, n_hard)
        eta = rng.uniform(-1.0, 1.0, n_hard)
        phi = _sample_phi(rng, n_hard, v2_hard, psi)
        terms = sp.particle_terms(phi, eta, q["a"], q["b"], HARMONIC)
        b = np.digitize(pt, PT_EDGES) - 1
        w = rng.lognormal(0.0, 0.5)
        np.add.at(out["num"][i], b, w * terms)
        np.add.at(out["num2"][i], b, (w * terms) ** 2)
        np.add.at(out["neg"][i], b[eta < 0], w * terms[eta < 0])
        np.add.at(out["neg2"][i], b[eta < 0], (w * terms[eta < 0]) ** 2)
        np.add.at(out["yld"][i], b, w)
        np.add.at(out["yld2"][i], b, w**2)
    return out


def test_three_subevent_recovers_v2_with_unequal_resolutions() -> None:
    toy = _three_subevent_toy(seed=5, n_events=3000, v2_hard=0.06)
    t = {k: v.sum(axis=0) for k, v in toy.items()}
    n = float(len(toy["ab"]))
    r_pos, r_neg = sp.three_subevent_resolutions(t["ab"] / n, t["ac"] / n, t["bc"] / n)
    # Expected squared resolutions: (v_a M_a)^2 for the negative window a, (v_b M_b)^2 for b.
    assert float(r_pos) == pytest.approx((0.10 * 2000) ** 2, rel=0.05)
    assert float(r_neg) == pytest.approx((0.10 * 500) ** 2, rel=0.05)
    result = sp.finalize_three_subevent(
        t["num"], t["num2"], t["neg"], t["neg2"], t["yld"], t["yld2"], (t["ab"], t["ac"], t["bc"], n)
    )
    pulls = (result.value - 0.06) / result.error
    assert np.all(np.abs(pulls) < 4)
    # The two-subevent reference assumes equal resolutions. Here it divides v_a M_a and v_b M_b terms by
    # sqrt(v_a M_a v_b M_b) = 100, giving (200 + 50) / 2 / 100 = 1.25 times the true v2 on average.
    two = sp.finalize(t["num"], t["num2"], t["yld"], t["yld2"], t["ab"], float(np.sum(toy["ab"] ** 2)), n)
    error_of_mean = np.sqrt(np.sum(result.error**2)) / result.error.size
    assert np.mean(two.value) == pytest.approx(1.25 * 0.06, abs=3 * error_of_mean)
    assert np.mean(result.value) == pytest.approx(0.06, abs=3 * error_of_mean)


def test_three_subevent_jackknife_matches_brute_force() -> None:
    toy = _three_subevent_toy(seed=8, n_events=60, v2_hard=0.06)
    groups = np.arange(60) % 6
    per_group = {k: np.zeros((6, *v.shape[1:])) for k, v in toy.items()}
    for k, v in toy.items():
        np.add.at(per_group[k], groups, v)
    counts = np.bincount(groups).astype(float)
    refs = tuple(np.column_stack([per_group[k], np.zeros(6), counts]) for k in ("ab", "ac", "bc"))
    result = sp.jackknife_three_subevent(per_group["num"], per_group["neg"], per_group["yld"], refs)

    def full(mask: np.ndarray) -> np.ndarray:
        t = {k: v[mask].sum(axis=0) for k, v in toy.items()}
        n = mask.sum()
        r_pos, r_neg = sp.three_subevent_resolutions(t["ab"] / n, t["ac"] / n, t["bc"] / n)
        return ((t["num"] - t["neg"]) / np.sqrt(r_pos) + t["neg"] / np.sqrt(r_neg)) / t["yld"]

    leave_out = np.array([full(groups != g) for g in range(6)])
    expected = np.sqrt(5 / 6 * np.sum((leave_out - leave_out.mean(axis=0)) ** 2, axis=0))
    np.testing.assert_allclose(result.value, full(np.ones(60, dtype=bool)), rtol=1e-12)
    np.testing.assert_allclose(result.error, expected, rtol=1e-10)
    # Holes are subtracted from every accumulator.
    holes = (0.1 * per_group["num"], 0.1 * per_group["neg"], 0.1 * per_group["yld"])
    with_holes = sp.jackknife_three_subevent(per_group["num"], per_group["neg"], per_group["yld"], refs, holes)
    np.testing.assert_allclose(with_holes.value, result.value, rtol=1e-12)


def test_unit_normalization_gives_event_plane_directions() -> None:
    soft, _ = _toy(seed=3, n_events=5, v2_ref=0.1, v2_hard=0.0, oversampling=2)
    masks = sp.window_masks(ETA_EDGES, WINDOW)
    unit = sp.reference_vectors(soft["count"], soft["q_cos"], soft["q_sin"], soft["oversampling"], masks, 2, "unit")
    raw = sp.reference_vectors(soft["count"], soft["q_cos"], soft["q_sin"], soft["oversampling"], masks, 2, "none")
    np.testing.assert_allclose(np.abs(unit.q_a), 1.0)
    np.testing.assert_allclose(np.abs(unit.q_b), 1.0)
    np.testing.assert_allclose(np.angle(unit.q_a), np.angle(raw.q_a))
    # Re(Q_A Q_B*) of unit vectors is cos n(Psi_A - Psi_B)
    np.testing.assert_allclose(unit.product(), np.cos(np.angle(raw.q_a) - np.angle(raw.q_b)))
