"""Tests for the scalar-product soft reference: settings, sidecar loading and particle selection.

The sidecar tests reuse the Qn-vector fixtures (see ``test_parse_qn_vector.py``) and compare the reference
vectors with the particle-level sums of the matching final state hadron files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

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
    assert (v2.pt, v2.eta_max, v2.window, v2.harmonic, v2.normalization) == ((5.0, 60.0), 2.5, (3.2, 4.9), 2, "none")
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
    masks = scalar_product.window_masks(edges, settings.window)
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
    assert settings.window == (3.0, 5.0)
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
