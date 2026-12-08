"""Tests for the cumulants v_n{2}(pT) and v_n{4}(pT): Q-cumulant sums against brute force, flow toys, jackknife,
settings and the sidecar loader."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from jetscape_analysis.analysis.reader import parse_qn_vector
from jetscape_analysis.analysis.utils import cumulant, scalar_product, soft_reference

_here = Path(__file__).parent / "parsing" / "qn_vector"
_ALICE = {
    "enabled": True,
    "centrality": [[5, 10]],
    "pt": [5.0, 50.0],
    "associated_hadron": {"eta": 0.8},
}


def _q(phi: np.ndarray, n: int) -> complex:
    return complex(np.exp(1j * n * phi).sum())


@pytest.mark.parametrize("n", [2, 3])
def test_reference_correlators_match_brute_force(n: int) -> None:
    rng = np.random.default_rng(1)
    phi = rng.uniform(-np.pi, np.pi, 7)
    m = len(phi)
    sums = cumulant.reference_correlators(_q(phi, n), _q(phi, 2 * n), m)
    two = sum(np.cos(n * (phi[a] - phi[b])) for a, b in itertools.permutations(range(m), 2))
    four = sum(np.cos(n * (phi[a] + phi[b] - phi[c] - phi[d])) for a, b, c, d in itertools.permutations(range(m), 4))
    np.testing.assert_allclose(sums["two"], two, rtol=1e-10)
    np.testing.assert_allclose(sums["four"], four, rtol=1e-10, atol=1e-9)
    assert sums["two_weight"] == m * (m - 1)
    assert sums["four_weight"] == m * (m - 1) * (m - 2) * (m - 3)


def test_particle_terms_match_brute_force() -> None:
    rng = np.random.default_rng(2)
    phi = rng.uniform(-np.pi, np.pi, 6)
    psi = rng.uniform(-np.pi, np.pi, 3)
    m = len(phi)
    two, four = cumulant.particle_terms(psi, _q(phi, 2), _q(phi, 4), m, 2)
    for i, p in enumerate(psi):
        expected_two = sum(np.cos(2 * (p - phi[a])) for a in range(m))
        expected_four = sum(
            np.cos(2 * (p + phi[a] - phi[b] - phi[c])) for a, b, c in itertools.permutations(range(m), 3)
        )
        np.testing.assert_allclose(two[i], expected_two, rtol=1e-10)
        np.testing.assert_allclose(four[i], expected_four, rtol=1e-10, atol=1e-9)
    assert cumulant.particle_weights(m) == (m, m * (m - 1) * (m - 2))


def _sample(rng: np.random.Generator, v2: float, psi: float, size: int) -> np.ndarray:
    """Azimuths from dN/dphi ~ 1 + 2 v2 cos 2(phi - psi), by rejection."""
    out = np.empty(0)
    while len(out) < size:
        phi = rng.uniform(-np.pi, np.pi, 2 * size)
        keep = rng.uniform(0, 1 + 2 * v2, 2 * size) < 1 + 2 * v2 * np.cos(2 * (phi - psi))
        out = np.concatenate([out, phi[keep]])
    return out[:size]


def _toy(rng: np.random.Generator, n_events: int, v2_ref: float, v2_poi: tuple[float, float], n_poi: int = 200):
    """Per-event accumulators of events with RFP flow v2_ref and POI flow v2_poi per pT bin (no fluctuations)."""
    reference = np.zeros((n_events, 4))
    particles = {k: np.zeros((n_events, 2)) for k in cumulant.PARTICLE_KEYS}
    for e in range(n_events):
        psi = rng.uniform(-np.pi, np.pi)
        rfp = _sample(rng, v2_ref, psi, 800)
        q, q2, m = _q(rfp, 2), _q(rfp, 4), len(rfp)
        sums = cumulant.reference_correlators(q, q2, m)
        reference[e] = [sums[k] for k in cumulant.REFERENCE_KEYS]
        w2, w4 = cumulant.particle_weights(m)
        for b, v in enumerate(v2_poi):
            two, four = cumulant.particle_terms(_sample(rng, v, psi, n_poi), q, q2, m, 2)
            particles["num2"][e, b] = two.sum()
            particles["den2"][e, b] = w2 * n_poi
            particles["num4"][e, b] = four.sum()
            particles["den4"][e, b] = w4 * n_poi
    return reference, particles


def test_flow_toy_recovers_v2() -> None:
    rng = np.random.default_rng(3)
    reference, particles = _toy(rng, 200, 0.10, (0.05, 0.20))
    result = cumulant.finalize(
        dict(zip(cumulant.REFERENCE_KEYS, reference.sum(axis=0), strict=True)),
        {k: v.sum(axis=0) for k, v in particles.items()},
    )
    assert result.cumulant < 0
    np.testing.assert_allclose(result.cumulant, -(0.10**4), rtol=0.3)
    np.testing.assert_allclose(result.value, [0.05, 0.20], atol=0.015)

    # Per-event groups -> jackknife over 20 groups; the error is finite and of the size of the spread
    groups = np.arange(len(reference)) % scalar_product.N_JACKKNIFE_GROUPS
    ref_groups = np.zeros((scalar_product.N_JACKKNIFE_GROUPS, 4))
    np.add.at(ref_groups, groups, reference)
    poi_groups = {}
    for k, v in particles.items():
        poi_groups[k] = np.zeros((scalar_product.N_JACKKNIFE_GROUPS, 2))
        np.add.at(poi_groups[k], groups, v)
    jk = cumulant.jackknife(ref_groups, poi_groups)
    np.testing.assert_allclose(jk.value, result.value)
    assert np.all(np.isfinite(jk.error))
    assert np.all(jk.error > 0)
    assert np.all(jk.error < 0.02)


def test_flow_toy_recovers_v2_two_particle() -> None:
    """v_n{2} = <<2'>>/sqrt(<<2>>) from the same accumulators; without nonflow or fluctuations it equals v_n{4}."""
    rng = np.random.default_rng(3)
    reference, particles = _toy(rng, 200, 0.10, (0.05, 0.20))
    ref = dict(zip(cumulant.REFERENCE_KEYS, reference.sum(axis=0), strict=True))
    summed = {k: v.sum(axis=0) for k, v in particles.items()}
    result = cumulant.finalize(ref, summed, order=2)
    np.testing.assert_allclose(result.c2, 0.10**2, rtol=0.15)
    np.testing.assert_allclose(result.value, [0.05, 0.20], atol=0.015)
    # By hand from the sums
    expected = (summed["num2"] / summed["den2"]) / np.sqrt(ref["two"] / ref["two_weight"])
    np.testing.assert_allclose(result.value, expected, rtol=1e-12)

    groups = np.arange(len(reference)) % scalar_product.N_JACKKNIFE_GROUPS
    ref_groups = np.zeros((scalar_product.N_JACKKNIFE_GROUPS, 4))
    np.add.at(ref_groups, groups, reference)
    poi_groups = {}
    for k, v in particles.items():
        poi_groups[k] = np.zeros((scalar_product.N_JACKKNIFE_GROUPS, 2))
        np.add.at(poi_groups[k], groups, v)
    jk = cumulant.jackknife(ref_groups, poi_groups, order=2)
    np.testing.assert_allclose(jk.value, result.value)
    assert np.all(np.isfinite(jk.error))
    # v_n{2} has a smaller statistical error than v_n{4} on the same events
    assert np.all(jk.error < cumulant.jackknife(ref_groups, poi_groups).error)


def test_two_particle_undefined_and_order_checks() -> None:
    particles = {"num2": np.array([1.0]), "den2": np.array([1.0]), "num4": np.array([1.0]), "den4": np.array([1.0])}
    # <<2>> <= 0: v_n{2} undefined, whatever c{4}
    reference = {"two": -1e-4, "two_weight": 1.0, "four": -1e-4, "four_weight": 1.0}
    assert np.isnan(cumulant.finalize(reference, particles, order=2).value).all()
    with pytest.raises(ValueError, match="order must be 2 or 4"):
        cumulant.finalize(reference, particles, order=6)


def test_two_particle_settings() -> None:
    name = "v2_two_particle_cumulants_cms"
    settings = soft_reference.CumulantSettings.from_config(name, _ALICE)
    assert (settings.harmonic, settings.order, settings.reference_eta) == (2, 2, 0.8)
    assert soft_reference.CumulantSettings.from_config("v3_four_particle_cumulants_x", _ALICE).order == 4
    assert soft_reference.is_cumulant_observable(name)
    assert not soft_reference.is_scalar_product_observable(name)
    assert soft_reference.cumulant_order(name) == 2
    assert soft_reference.cumulant_order("v2_four_particle_cumulants_star") == 4
    with pytest.raises(ValueError, match="not a cumulant"):
        soft_reference.cumulant_order("v2_sp_cms")
    config = {name: _ALICE, "v2_four_particle_cumulants_cms": _ALICE}
    assert sorted(soft_reference.cumulant_observables(config)) == ["v2_four_particle_cumulants_cms", name]


def test_holes_are_subtracted() -> None:
    rng = np.random.default_rng(4)
    reference, particles = _toy(rng, 60, 0.10, (0.15, 0.15))
    ref = dict(zip(cumulant.REFERENCE_KEYS, reference.sum(axis=0), strict=True))
    summed = {k: v.sum(axis=0) for k, v in particles.items()}
    # Holes: a copy of a third of the particles; adding them to the particles and subtracting them is a no-op
    holes = {k: v[:20].sum(axis=0) for k, v in particles.items()}
    with_holes = {k: summed[k] + holes[k] for k in summed}
    np.testing.assert_allclose(
        cumulant.finalize(ref, with_holes, holes).value, cumulant.finalize(ref, summed).value, rtol=1e-12
    )


def test_undefined_without_flow() -> None:
    """Isotropic events: c{4} fluctuates around zero; where it is not negative, v_n{4} is NaN."""
    reference = {"two": 0.0, "two_weight": 1.0, "four": 1e-6, "four_weight": 1.0}
    particles = {"num2": np.array([1.0]), "den2": np.array([1.0]), "num4": np.array([1.0]), "den4": np.array([1.0])}
    assert np.isnan(cumulant.finalize(reference, particles).value).all()
    # Empty bins are NaN too
    reference["four"] = -1e-4
    particles["den2"] = np.array([0.0])
    assert np.isnan(cumulant.finalize(reference, particles).value).all()


def test_jackknife_undefined_when_a_leave_one_out_flips_sign() -> None:
    # Group 0 alone carries the negative c{4}: leaving it out gives c{4} = 0 -> NaN error
    reference = np.array([[0.0, 1.0, -1e-4, 1.0], [0.0, 1.0, 0.0, 1.0]])
    particles = {k: np.ones((2, 1)) for k in cumulant.PARTICLE_KEYS}
    jk = cumulant.jackknife(reference, particles)
    assert np.isfinite(jk.value).all()
    assert np.isnan(jk.error).all()
    with pytest.raises(ValueError, match="Inconsistent"):
        cumulant.jackknife(reference[:, :3], particles)


def test_reference_cells() -> None:
    edges = np.linspace(-5.2, 5.2, 105)
    cells = cumulant.reference_cells(edges, 0.8)
    assert cells.sum() == 16
    np.testing.assert_allclose(edges[:-1][cells].min(), -0.8, atol=1e-9)
    np.testing.assert_allclose(edges[1:][cells].max(), 0.8, atol=1e-9)
    with pytest.raises(ValueError, match="cell edge"):
        cumulant.reference_cells(edges, 0.75)


def test_settings_from_config() -> None:
    settings = soft_reference.CumulantSettings.from_config("v2_four_particle_cumulants_alice", _ALICE)
    assert settings.harmonic == 2
    assert settings.reference_eta == 0.8
    assert settings.pt == (5.0, 50.0)
    assert soft_reference.is_cumulant_observable("v2_four_particle_cumulants_cms")
    assert not soft_reference.is_cumulant_observable("v2_sp_atlas")
    assert not soft_reference.is_scalar_product_observable("v2_four_particle_cumulants_cms")
    with pytest.raises(ValueError, match="trigger_hadron"):
        soft_reference.CumulantSettings.from_config(
            "v2_four_particle_cumulants_alice", {**_ALICE, "trigger_hadron": {"eta": [2.8, 5.1]}}
        )
    with pytest.raises(ValueError, match="not a cumulant"):
        soft_reference.CumulantSettings.from_config("v2_sp_atlas", _ALICE)
    config = {
        "v2_four_particle_cumulants_alice": _ALICE,
        "v2_four_particle_cumulants_cms": {**_ALICE, "enabled": False},
        "v2_sp_atlas": {"enabled": True},
    }
    assert list(soft_reference.cumulant_observables(config)) == ["v2_four_particle_cumulants_alice"]
    assert soft_reference.sp_observables({"v2_four_particle_cumulants_alice": _ALICE}) == {}


def test_load_soft_reference_cumulant(tmp_path: Path) -> None:
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    name = "v2_four_particle_cumulants_alice"
    settings = soft_reference.CumulantSettings.from_config(name, _ALICE)
    table = soft_reference.load_soft_reference(sidecar[0], {}, {name: settings})
    expected = json.loads((_here / "qn_oversample3_expected.json").read_text())
    cells = cumulant.reference_cells(np.linspace(-5.2, 5.2, 105), 0.8)
    for event_id in (1, 4):
        row = table.row(event_id)
        assert row is not None
        flow = table.reference_flow(name, row)
        assert flow is not None
        event = expected["events"][str(event_id)]
        count = np.asarray(event["count"])
        q = np.asarray(event["q_cos"]) + 1j * np.asarray(event["q_sin"])
        multiplicity = count[cells].sum()
        assert flow[2] == multiplicity
        # Raw sums (no oversampling normalization); the Qn file rounds per-cell means
        np.testing.assert_allclose(
            flow[:2], [q[1][cells].sum(), q[3][cells].sum()], rtol=1e-5, atol=1e-6 * multiplicity
        )


def test_load_soft_reference_cumulant_needs_q2n(tmp_path: Path) -> None:
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample1.dat.gz", events_per_chunk=-1, n_harmonics=3
    )
    name = "v2_four_particle_cumulants_alice"
    settings = soft_reference.CumulantSettings.from_config(name, _ALICE)
    with pytest.raises(ValueError, match="needs Q_4"):
        soft_reference.load_soft_reference(sidecar[0], {}, {name: settings})
