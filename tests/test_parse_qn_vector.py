"""Tests for the Qn-vector parser and its per-event soft-reference reduction.

The fixtures are trimmed outputs of the STAT v5.3 image (JETSCAPE 3.7.2-RC), 5.02 TeV PbPb 5-10%, with
hydro reuse and decay-only SMASH. ``qn_oversample3`` has three oversampled iSS events per event and
``qn_oversample1`` one. Each keeps the charged (9999) and pi+ (211) grids. The ``_expected.json`` files hold
particle-level sums from the matching final state hadron files (status 11/27 charged hadrons inside the writer
range), binned in pseudorapidity like the writer.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
from jetscape_analysis.analysis.reader import parse_qn_vector

_here = Path(__file__).parent / "parsing" / "qn_vector"
_GRID = parse_qn_vector.QnGrid(pt_min=0.0, pt_max=6.0, n_pt=30, eta_min=-5.2, eta_max=5.2, n_eta=104, n_order=7)


def _read_all(filename: Path, **kwargs) -> ak.Array:
    chunks = [arrays for _, arrays in parse_qn_vector.read(filename, events_per_chunk=-1, **kwargs)]
    assert len(chunks) == 1
    return chunks[0]


def _lines(name: str) -> list[str]:
    with gzip.open(_here / f"{name}.dat.gz", "rt") as f:
        return f.readlines()


@pytest.mark.parametrize(
    ("name", "event_ids", "oversampling", "centrality"),
    [("qn_oversample3", [1, 4], 3, [8.5, 7.5]), ("qn_oversample1", [2], 1, [8.5])],
    ids=["oversampling 3", "oversampling 1"],
)
def test_reduction_matches_particles(
    name: str, event_ids: list[int], oversampling: int, centrality: list[float]
) -> None:
    arrays = _read_all(_here / f"{name}.dat.gz")
    expected = json.loads((_here / f"{name}_expected.json").read_text())

    assert arrays.event_ID.tolist() == event_ids
    assert arrays.oversampling.tolist() == [oversampling] * len(event_ids)
    assert np.allclose(ak.to_numpy(arrays.centrality), centrality)

    for i, event_id in enumerate(event_ids):
        ref = expected["events"][str(event_id)]
        # Counts are exact integers.
        np.testing.assert_array_equal(ak.to_numpy(arrays["count"][i]), ref["count"])
        # Harmonic sums are count x printed mean (6 significant digits), so allow a small absolute error.
        np.testing.assert_allclose(ak.to_numpy(arrays.q_cos[i]), ref["q_cos"], rtol=1e-5, atol=2e-3)
        np.testing.assert_allclose(ak.to_numpy(arrays.q_sin[i]), ref["q_sin"], rtol=1e-5, atol=2e-3)
        # ET is written divided by the oversampling and restored by the parser.
        np.testing.assert_allclose(ak.to_numpy(arrays.et[i]), ref["et"], rtol=1e-5, atol=1e-4)


def test_parse_to_parquet_chunks_and_metadata(tmp_path: Path) -> None:
    written = parse_qn_vector.parse_to_parquet(
        base_output_filename=tmp_path / "jetscape_QnVector.parquet",
        input_filename=_here / "qn_oversample3.dat.gz",
        events_per_chunk=1,
    )
    assert [p.name for p in written] == ["jetscape_QnVector_00.parquet", "jetscape_QnVector_01.parquet"]

    reference = _read_all(_here / "qn_oversample3.dat.gz")
    for i, path in enumerate(written):
        arrays = ak.from_parquet(path)
        assert arrays.event_ID.tolist() == [reference.event_ID[i]]
        for field in ("count", "et", "q_cos", "q_sin"):
            np.testing.assert_array_equal(ak.to_numpy(arrays[field][0]), ak.to_numpy(reference[field][i]))

        metadata = parse_qn_vector.read_parquet_metadata(path)
        assert parse_qn_vector.QnGrid(**metadata["grid"]) == _GRID
        assert metadata["n_harmonics"] == 4
        assert metadata["pid"] == parse_qn_vector.CHARGED_PID


def test_grid_from_header() -> None:
    grid, _ = next(parse_qn_vector.read(_here / "qn_oversample1.dat.gz", events_per_chunk=-1))
    assert grid == _GRID
    np.testing.assert_allclose(grid.eta_edges()[[84, 101]], [3.2, 4.9])


def test_missing_grid_header(tmp_path: Path) -> None:
    lines = [line for line in _lines("qn_oversample1") if "pTmin" not in line]
    path = tmp_path / "no_grid.dat"
    path.write_text("".join(lines))
    with pytest.raises(ValueError, match="No Qn grid"):
        _read_all(path)
    # An explicit grid is accepted for older files.
    arrays = _read_all(path, grid=_GRID)
    assert arrays.event_ID.tolist() == [2]


def test_grid_mismatch() -> None:
    wrong = parse_qn_vector.QnGrid(pt_min=0.0, pt_max=6.0, n_pt=30, eta_min=-4.0, eta_max=4.0, n_eta=80, n_order=7)
    with pytest.raises(ValueError, match="differs from the file header"):
        _read_all(_here / "qn_oversample1.dat.gz", grid=wrong)


def test_truncated_event_is_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lines = _lines("qn_oversample3")
    # Drop the closing line and cut the last event in the middle of its charged grid.
    last_header = max(i for i, line in enumerate(lines) if line.startswith("#\tEvent\t4"))
    first_charged = next(i for i in range(last_header, len(lines)) if lines[i].startswith("9999 "))
    path = tmp_path / "truncated.dat"
    path.write_text("".join(lines[: first_charged + 100]))

    with caplog.at_level(logging.WARNING):
        arrays = _read_all(path)
    assert arrays.event_ID.tolist() == [1]
    assert "Skipping event 4" in caplog.text
    assert "no closing 'End' line" in caplog.text


def test_too_many_harmonics() -> None:
    with pytest.raises(ValueError, match="Requested 7 harmonics"):
        _read_all(_here / "qn_oversample1.dat.gz", n_harmonics=7)


def test_infer_oversampling_inconsistent() -> None:
    grid = parse_qn_vector.QnGrid(pt_min=0.0, pt_max=1.0, n_pt=1, eta_min=0.0, eta_max=1.0, n_eta=2, n_order=2)
    block = np.zeros((2, grid.n_columns))
    # Cell area dpT x deta = 0.5, so dN/dpTdy = count / (oversampling x 0.5).
    block[:, -1] = [4, 6]
    # These cells imply oversampling 2 and 3.
    block[:, 6] = [4, 4]
    with pytest.raises(ValueError, match="Inconsistent oversampling"):
        parse_qn_vector.infer_oversampling(block, grid)
    block[:, 6] = [4, 6]
    assert parse_qn_vector.infer_oversampling(block, grid) == 2
