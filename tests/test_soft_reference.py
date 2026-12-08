"""Tests for the scalar-product soft reference: settings, sidecar loading and particle selection.

The sidecar tests reuse the Qn-vector fixtures (see ``test_parse_qn_vector.py``) and compare the reference
vectors with the particle-level sums of the matching final state hadron files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import attrs
import numpy as np
import pytest
from jetscape_analysis.analysis.reader import parse_qn_vector, skim_ascii
from jetscape_analysis.analysis.utils import scalar_product, soft_reference

_here = Path(__file__).parent / "parsing" / "qn_vector"
_ATLAS = {
    "enabled": True,
    "centrality": [[0, 5], [5, 10]],
    "pt": [5.0, 60.0],
    "trigger_hadron": {"eta": [3.2, 4.9]},
    "associated_hadron": {"eta": 2.5},
}


_ALICE = {
    "pt": [5.0, 50.0],
    "trigger_hadron": {"eta": [2.8, 5.1]},
    "resolution_subevent": {"eta": [-3.6, -1.7]},
    "associated_hadron": {"eta": 0.8},
    "tracker_subevent": {"eta": 0.8},
}


_CMS = {
    "pt": [5.0, 100.0],
    "trigger_hadron": {"eta": [3.0, 5.0]},
    "associated_hadron": {"eta": 1.0},
    "tracker_subevent": {"eta": 0.75},
}


def test_qn_vector_path() -> None:
    path = Path("/data/jetscape_PbPb_Run0005_5020_0001_final_state_hadrons_00.parquet")
    assert soft_reference.qn_vector_path(path) == Path("/data/jetscape_PbPb_Run0005_5020_0001_QnVector_00.parquet")
    with pytest.raises(ValueError, match="final_state_hadrons"):
        soft_reference.qn_vector_path("/data/test.parquet")


def test_settings_from_config() -> None:
    config = {
        "v2_sp_atlas": _ATLAS,
        "v3_sp_atlas": {**_ATLAS, "reference_normalization": "count"},
        "v4_sp_atlas": _ATLAS,
        "v2_sp_cms": {**_ATLAS, "enabled": False},
        "v2_ep_atlas": _ATLAS,
        "v2_ep_cms": {"enabled": True, "event_plane": "header"},
    }
    settings = soft_reference.sp_observables(config)
    assert sorted(settings) == ["v2_ep_atlas", "v2_sp_atlas", "v3_sp_atlas", "v4_sp_atlas"]
    assert (settings["v2_ep_atlas"].harmonic, settings["v2_ep_atlas"].normalization) == (2, "unit")
    with pytest.raises(ValueError, match="unit length"):
        soft_reference.SPSettings.from_config("v2_ep_atlas", {**_ATLAS, "reference_normalization": "none"})
    with pytest.raises(ValueError, match="event_plane applies"):
        soft_reference.SPSettings.from_config("v2_sp_atlas", {**_ATLAS, "event_plane": "qn"})
    with pytest.raises(ValueError, match="unknown event_plane"):
        soft_reference.sp_observables({"v2_ep_atlas": {**_ATLAS, "event_plane": "truth"}})
    assert soft_reference.is_event_plane_observable("v2_ep_atlas")
    assert not soft_reference.uses_qn_reference("v2_ep_atlas", {"event_plane": "header"})
    v2 = settings["v2_sp_atlas"]
    assert (v2.pt, v2.eta_max, v2.harmonic, v2.normalization) == ((5.0, 60.0), 2.5, 2, "none")
    assert (v2.window_a, v2.window_b, v2.fixed_pairing) == ((-4.9, -3.2), (3.2, 4.9), False)
    assert (settings["v3_sp_atlas"].harmonic, settings["v3_sp_atlas"].normalization) == (3, "count")
    assert settings["v4_sp_atlas"].harmonic == 4
    with pytest.raises(ValueError, match="comes from the observable name"):
        soft_reference.SPSettings.from_config("v3_sp_atlas", {**_ATLAS, "harmonic": 3})
    with pytest.raises(ValueError, match="not a flow observable with a Qn reference"):
        soft_reference.SPSettings.from_config("vn_sp_atlas", _ATLAS)
    assert soft_reference.is_scalar_product_observable("v12_sp_alice")
    assert not soft_reference.is_scalar_product_observable("v2_ep_atlas")
    assert not soft_reference.is_scalar_product_observable("v2_four_particle_cumulants_cms")
    with pytest.raises(ValueError, match="reference_normalization"):
        soft_reference.SPSettings.from_config("v2_sp_atlas", {**_ATLAS, "reference_normalization": "et"})


def test_select_particles() -> None:
    settings = soft_reference.SPSettings.from_config("v2_sp_atlas", _ATLAS)
    pt = np.array([10.0, 4.0, 10.0, 10.0, 70.0, 10.0])
    eta = np.array([0.5, 0.5, 2.6, -2.4, 0.0, 1.0])
    pid = np.array([211, -211, 321, -2212, 211, 22])
    np.testing.assert_array_equal(
        soft_reference.select_particles(pt, eta, pid, settings), [True, False, False, True, False, False]
    )


def _expected_vectors(expected: dict, event_id: int, settings: soft_reference.SPSettings, k: int) -> tuple:
    edges = np.linspace(-5.2, 5.2, 105)
    masks = [scalar_product.window_mask(edges, w) for w in (settings.window_a, settings.window_b)]
    event = expected["events"][str(event_id)]
    count = np.asarray(event["count"])
    q = np.asarray(event["q_cos"])[settings.harmonic - 1] + 1j * np.asarray(event["q_sin"])[settings.harmonic - 1]
    vectors = []
    for mask in masks:
        denominator = count[mask].sum() if settings.normalization == "count" else k
        vectors.append(q[mask].sum() / denominator)
    return tuple(vectors)


@pytest.mark.parametrize("normalization", ["none", "count"])
@pytest.mark.parametrize("harmonic", [2, 3, 4])
def test_load_soft_reference_matches_particles(tmp_path: Path, normalization: str, harmonic: int) -> None:
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    assert sidecar == [tmp_path / "x_QnVector_00.parquet"]
    name = f"v{harmonic}_sp_atlas"
    settings = soft_reference.SPSettings.from_config(name, {**_ATLAS, "reference_normalization": normalization})
    table = soft_reference.load_soft_reference(sidecar[0], {name: settings})
    expected = json.loads((_here / "qn_oversample3_expected.json").read_text())

    np.testing.assert_array_equal(table.event_ids, [1, 4])
    np.testing.assert_allclose(table.centrality, [8.5, 7.5])
    assert table.row(2) is None
    for event_id in (1, 4):
        row = table.row(event_id)
        assert row is not None
        reference = table.reference(name, row)
        assert reference is not None
        # The Qn file rounds per-cell means: the error is ~1e-8 of the window multiplicity for every harmonic,
        # which is a larger relative error when the vector is small (e.g. n = 4).
        # With "count" normalization the vectors are already divided by the multiplicity.
        multiplicity = np.asarray(expected["events"][str(event_id)]["count"]).sum() / 3
        scale = multiplicity if normalization == "none" else 1.0
        assert reference[2] is None
        np.testing.assert_allclose(
            reference[:2], _expected_vectors(expected, event_id, settings, k=3), rtol=1e-5, atol=1e-6 * scale
        )


def test_load_soft_reference_rejects_missing_harmonic(tmp_path: Path) -> None:
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample1.dat.gz", events_per_chunk=-1, n_harmonics=2
    )
    settings = soft_reference.SPSettings.from_config("v3_sp_atlas", _ATLAS)
    with pytest.raises(ValueError, match="harmonic 3"):
        soft_reference.load_soft_reference(sidecar[0], {"v3_sp_atlas": settings})


def test_skim_writes_qn_sidecar(tmp_path: Path) -> None:
    hadrons = tmp_path / "job_final_state_hadrons.dat.gz"
    hadrons.touch()
    shutil.copy(_here / "qn_oversample3.dat.gz", tmp_path / "job_QnVector.dat.gz")
    output = tmp_path / "out" / "jetscape_PbPb_Run0001_5020_0000_final_state_hadrons.parquet"
    skim = skim_ascii.SkimAscii(input_file=hadrons, output_dir=output, events_per_chunk=1)
    skim.skim_qn_vector()
    written = sorted((tmp_path / "out").glob("*.parquet"))
    assert [p.name for p in written] == [
        "jetscape_PbPb_Run0001_5020_0000_QnVector_00.parquet",
        "jetscape_PbPb_Run0001_5020_0000_QnVector_01.parquet",
    ]
    # The analyzer finds chunk i of the sidecar from chunk i of the hadrons.
    hadron_chunk = output.with_name(f"{output.stem}_01.parquet")
    assert soft_reference.qn_vector_path(hadron_chunk) == written[1]


def test_skim_without_qn_file(tmp_path: Path) -> None:
    hadrons = tmp_path / "job_final_state_hadrons.dat"
    hadrons.touch()
    output = tmp_path / "out" / "job_final_state_hadrons.parquet"
    skim_ascii.SkimAscii(input_file=hadrons, output_dir=output).skim_qn_vector()
    assert not (tmp_path / "out").exists()


def test_weighted_mean_with_holes() -> None:
    mean, variance = scalar_product.weighted_mean(
        numerator=np.array([2.0, 1.0, 0.0]),
        numerator_sumw2=np.array([0.5, 0.5, 0.0]),
        yield_=np.array([10.0, 2.0, 0.0]),
        yield_sumw2=np.array([10.0, 2.0, 0.0]),
        numerator_holes=np.array([1.0, 0.0, 0.0]),
        numerator_holes_sumw2=np.array([0.25, 0.0, 0.0]),
        yield_holes=np.array([5.0, 2.0, 0.0]),
        yield_holes_sumw2=np.array([5.0, 2.0, 0.0]),
    )
    np.testing.assert_allclose(mean[0], 0.2)
    np.testing.assert_allclose(variance[0], 0.75 / 25 + 0.04 * 15 / 25)
    assert np.isnan(mean[1:]).all()
    assert np.isnan(variance[1:]).all()


def test_hydro_source() -> None:
    assert (
        soft_reference.hydro_source("/x/jetscape_PbPb_Run0005_5020_0001_final_state_hadrons_00.parquet")
        == "jetscape_PbPb_Run0005_5020_0001"
    )
    # Chunks of one run share the source, so their hydros land in the same groups.
    assert soft_reference.hydro_source("a_final_state_hadrons_00.parquet") == soft_reference.hydro_source(
        "a_final_state_hadrons_01.parquet"
    )
    assert soft_reference.hydro_source("/x/custom.parquet") == "custom"


def test_hydro_grouping() -> None:
    grouping = soft_reference.HydroGrouping(source="run", n_reuse_hydro=3)
    groups = [grouping.group(e, centrality=5.0 if e <= 3 else 7.0) for e in range(1, 7)]
    assert groups[:3] == [scalar_product.jackknife_group("run", 0)] * 3
    assert groups[3:] == [scalar_product.jackknife_group("run", 1)] * 3
    assert grouping.centrality_conflicts == 0
    grouping.group(2, centrality=9.0)
    assert grouping.centrality_conflicts == 1

    whole_run = soft_reference.HydroGrouping(source="run", n_reuse_hydro=None)
    assert {whole_run.group(e, centrality=float(e)) for e in range(1, 50)} == {scalar_product.jackknife_group("run", 0)}
    assert whole_run.centrality_conflicts == 0


@pytest.mark.parametrize("normalization", ["none", "count"])
def test_load_three_subevent_reference(tmp_path: Path, normalization: str) -> None:
    """The tracker subevent Q_C (|eta| < 0.75, edge cells half-weighted) matches the particle-level cell sums."""
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    block = {**_CMS, "reference_normalization": normalization}
    settings = soft_reference.SPSettings.from_config("v2_sp_cms", block)
    assert settings.tracker_eta == 0.75
    assert (settings.window_a, settings.window_b) == ((-5.0, -3.0), (3.0, 5.0))
    table = soft_reference.load_soft_reference(sidecar[0], {"v2_sp_cms": settings})
    expected = json.loads((_here / "qn_oversample3_expected.json").read_text())
    weights = scalar_product.cell_weights(np.linspace(-5.2, 5.2, 105), 0.75)
    for event_id in (1, 4):
        row = table.row(event_id)
        assert row is not None
        reference = table.reference("v2_sp_cms", row)
        assert reference is not None
        q_a, q_b, q_c = reference
        event = expected["events"][str(event_id)]
        count = np.asarray(event["count"])
        q = np.asarray(event["q_cos"])[1] + 1j * np.asarray(event["q_sin"])[1]
        multiplicity = (count * weights).sum()
        expected_c = (q * weights).sum() / (multiplicity if normalization == "count" else 3)
        scale = multiplicity / 3 if normalization == "none" else 1.0
        assert q_c is not None
        np.testing.assert_allclose(q_c, expected_c, rtol=1e-5, atol=1e-6 * scale)
        np.testing.assert_allclose(
            [q_a, q_b], _expected_vectors(expected, event_id, settings, k=3), rtol=1e-5, atol=1e-6 * scale
        )


def test_alice_settings_and_reference(tmp_path: Path) -> None:
    """ALICE: A is V0A (2.8 < eta < 5.1), B is V0C (-3.6 < eta < -1.7), C is |eta| < 0.8; fixed pairing."""
    settings = soft_reference.SPSettings.from_config("v2_sp_alice", _ALICE)
    assert (settings.window_a, settings.window_b) == ((2.8, 5.1), (-3.6, -1.7))
    assert (settings.tracker_eta, settings.fixed_pairing, settings.eta_max) == (0.8, True, 0.8)
    for n in (3, 4):
        higher = soft_reference.SPSettings.from_config(f"v{n}_sp_alice", _ALICE)
        assert (higher.harmonic, higher.window_a, higher.fixed_pairing) == (n, (2.8, 5.1), True)
    no_tracker = {k: v for k, v in _ALICE.items() if k != "tracker_subevent"}
    with pytest.raises(ValueError, match="needs a tracker_subevent"):
        soft_reference.SPSettings.from_config("v2_sp_alice", no_tracker)

    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    table = soft_reference.load_soft_reference(sidecar[0], {"v2_sp_alice": settings})
    expected = json.loads((_here / "qn_oversample3_expected.json").read_text())
    centers = 0.5 * (np.linspace(-5.2, 5.2, 105)[:-1] + np.linspace(-5.2, 5.2, 105)[1:])
    for event_id in (1, 4):
        row = table.row(event_id)
        assert row is not None
        reference = table.reference("v2_sp_alice", row)
        assert reference is not None
        event = expected["events"][str(event_id)]
        count = np.asarray(event["count"])
        q = np.asarray(event["q_cos"])[1] + 1j * np.asarray(event["q_sin"])[1]
        cells = {
            "a": (centers > 2.8) & (centers < 5.1),
            "b": (centers > -3.6) & (centers < -1.7),
            "c": np.abs(centers) < 0.8,
        }
        scale = count[cells["c"]].sum() / 3
        for value, mask in zip(reference, cells.values(), strict=True):
            np.testing.assert_allclose(value, q[mask].sum() / 3, rtol=1e-5, atol=1e-6 * scale)


@pytest.mark.parametrize("sqrts", [2760, 5020])
def test_shipped_configs_parse(sqrts: int) -> None:
    """Every enabled Qn-reference and cumulant block of the shipped configs parses; ALICE SP uses V0A/V0C/TPC."""
    yaml = pytest.importorskip("yaml")
    config_path = _here.parents[2] / "config" / f"STAT_{sqrts}.yaml"
    with config_path.open() as f:
        hadron_correlation = yaml.safe_load(f)["hadron_correlation"]
    sp = soft_reference.sp_observables(hadron_correlation)
    cumulants = soft_reference.cumulant_observables(hadron_correlation)
    for n in (2, 3, 4):
        alice = sp[f"v{n}_sp_alice"]
        assert (alice.harmonic, alice.window_a, alice.window_b) == (n, (2.8, 5.1), (-3.6, -1.7))
        assert (alice.tracker_eta, alice.fixed_pairing, alice.eta_max) == (0.8, True, 0.8)
    assert cumulants["v2_four_particle_cumulants_alice"].eta_max == 0.8


def test_pairing_and_eta_range_settings() -> None:
    """pairing: average (ALICE 2012), full (ATLAS full FCal), and |eta| slices of the particles (ATLAS PLB 707)."""
    average = soft_reference.SPSettings.from_config("v2_ep_alice", {**_ALICE, "pairing": "average"})
    assert (average.pairing, average.normalization, average.fixed_pairing) == ("average", "unit", False)
    full = soft_reference.SPSettings.from_config("v3_ep_atlas", {**_ATLAS, "pairing": "full"})
    assert (full.pairing, full.harmonic, full.window_a) == ("full", 3, (-4.9, -3.2))
    with pytest.raises(ValueError, match="unknown pairing"):
        soft_reference.SPSettings.from_config("v2_ep_atlas", {**_ATLAS, "pairing": "both"})
    with pytest.raises(ValueError, match="needs a resolution_subevent"):
        soft_reference.SPSettings.from_config("v2_ep_atlas", {**_ATLAS, "pairing": "average"})
    with pytest.raises(ValueError, match="needs no resolution_subevent"):
        soft_reference.SPSettings.from_config("v2_sp_alice", {**_ALICE, "pairing": "opposite"})
    with pytest.raises(ValueError, match="two-subevent event-plane"):
        soft_reference.SPSettings.from_config("v2_sp_atlas", {**_ATLAS, "pairing": "full"})

    sliced = soft_reference.SPSettings.from_config(
        "v2_ep_atlas_eta_1_2", {**_ATLAS, "associated_hadron": {"eta": [1.0, 2.0]}}
    )
    assert (sliced.eta_min, sliced.eta_max) == (1.0, 2.0)
    pt, eta = np.full(5, 10.0), np.array([0.5, -1.0, 1.5, -1.99, 2.0])
    selected = soft_reference.select_particles(pt, eta, np.full(5, 211), sliced)
    assert selected.tolist() == [False, True, True, True, False]
    with pytest.raises(ValueError, match="eta_min < eta_max"):
        soft_reference.SPSettings.from_config("v2_ep_atlas", {**_ATLAS, "associated_hadron": {"eta": [2.0, 1.0]}})


def test_full_vector_is_the_summed_windows(tmp_path: Path) -> None:
    """With unit normalization, Q_full points along the sum of the raw window vectors."""
    settings = soft_reference.SPSettings.from_config("v2_ep_atlas", {**_ATLAS, "pairing": "full"})
    raw = attrs.evolve(settings, normalization="none")
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    table = soft_reference.load_soft_reference(sidecar[0], {"full": settings, "raw": raw})
    for event_id in (1, 4):
        row = table.row(event_id)
        assert row is not None
        q_a, q_b, _ = table.reference("raw", row)
        q_full = table.full_vector("full", row)
        assert abs(q_full) == pytest.approx(1.0)
        assert np.angle(q_full) == pytest.approx(np.angle(q_a + q_b))


def test_poi_species() -> None:
    """associated_hadron.species selects charged hadrons (default) or neutral pions (PHENIX pi0 v2)."""
    pi0 = soft_reference.SPSettings.from_config(
        "v2_ep_phenix", {**_ATLAS, "associated_hadron": {"eta": 0.35, "species": "pi0"}}
    )
    charged = soft_reference.SPSettings.from_config("v2_ep_atlas", _ATLAS)
    pt, eta, pid = np.full(4, 10.0), np.zeros(4), np.array([111, 211, -211, 22])
    assert soft_reference.select_particles(pt, eta, pid, pi0).tolist() == [True, False, False, False]
    assert soft_reference.select_particles(pt, eta, pid, charged).tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match=r"unknown associated_hadron\.species"):
        soft_reference.SPSettings.from_config(
            "v2_ep_atlas", {**_ATLAS, "associated_hadron": {"eta": 1, "species": "eta"}}
        )


def test_union_of_forward_ranges(tmp_path: Path) -> None:
    """trigger_hadron.eta as a list of |eta| ranges (PHENIX RXN_in + MPC): Q of the union is the sum over the ranges."""
    block = {**_ATLAS, "trigger_hadron": {"eta": [[3.1, 3.9], [1.5, 2.8]]}}
    union = soft_reference.SPSettings.from_config("v2_sp_phenix", block)
    assert (union.window_a, union.window_b, union.extra_ranges) == ((-2.8, -1.5), (1.5, 2.8), ((3.1, 3.9),))
    inner = soft_reference.SPSettings.from_config("v2_sp_x", {**_ATLAS, "trigger_hadron": {"eta": [1.5, 2.8]}})
    outer = soft_reference.SPSettings.from_config("v2_sp_y", {**_ATLAS, "trigger_hadron": {"eta": [3.1, 3.9]}})
    sidecar = parse_qn_vector.parse_to_parquet(
        tmp_path / "x_QnVector.parquet", _here / "qn_oversample3.dat.gz", events_per_chunk=10
    )
    table = soft_reference.load_soft_reference(sidecar[0], {"u": union, "i": inner, "o": outer})
    for name in ("q_a", "q_b"):
        np.testing.assert_allclose(
            getattr(table.vectors["u"], name), getattr(table.vectors["i"], name) + getattr(table.vectors["o"], name)
        )
    with pytest.raises(ValueError, match="overlap"):
        soft_reference.SPSettings.from_config(
            "v2_sp_z", {**_ATLAS, "trigger_hadron": {"eta": [[1.5, 3.2], [3.1, 3.9]]}}
        )
    with pytest.raises(ValueError, match="mirrored windows"):
        soft_reference.SPSettings.from_config(
            "v2_sp_alice", {**_ALICE, "trigger_hadron": {"eta": [[2.8, 3.0], [3.2, 5.1]]}}
        )


def test_shipped_200_config_parses() -> None:
    """STAT_200: PHENIX pi0 v2 with the RXN_in + MPC full plane, and STAR v2{4} at |eta| < 1.3."""
    yaml = pytest.importorskip("yaml")
    with (_here.parents[2] / "config" / "STAT_200.yaml").open() as f:
        hadron_correlation = yaml.safe_load(f)["hadron_correlation"]
    phenix = soft_reference.sp_observables(hadron_correlation)["v2_ep_pi0_phenix"]
    assert (phenix.pairing, phenix.pids, phenix.eta_max) == ("full", (111,), 0.35)
    assert (phenix.window_b, phenix.extra_ranges) == ((1.5, 2.8), ((3.1, 3.9),))
    assert soft_reference.cumulant_observables(hadron_correlation)["v2_four_particle_cumulants_star"].eta_max == 1.3


def test_cumulant_settings_species_and_eta():
    block = {"pt": [5, 50], "associated_hadron": {"eta": 0.8, "species": "pi0"}}
    settings = soft_reference.CumulantSettings.from_config("v2_four_particle_cumulants_x", block)
    assert settings.pids == (111,)
    assert settings.eta_max == 0.8
    with pytest.raises(ValueError, match="single"):
        soft_reference.CumulantSettings.from_config(
            "v2_four_particle_cumulants_x", {"pt": [5, 50], "associated_hadron": {"eta": [0.5, 0.8]}}
        )
