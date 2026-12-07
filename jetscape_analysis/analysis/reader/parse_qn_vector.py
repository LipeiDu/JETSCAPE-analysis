"""Parse JETSCAPE Qn-vector ASCII files into compact per-event soft references stored as parquet.

The JETSCAPE Qn writer (``JetScapeWriterQnVectorAscii``) writes, for every event, a (pT, y) grid for
several particle species. Each cell holds the mean pT and y, the transverse energy and dN/dpTdy (both
divided by the number of oversampled iSS events), the count-weighted means of cos(n phi) and sin(n phi)
with their errors, and finally the raw particle count over all oversampled events. Only status 11 and 27
(iSS and SMASH) hadrons enter the writer.

For hard-sector flow observables we only need a soft reference. For each event we therefore keep only the
charged-particle grid (PID 9999, binned in pseudorapidity), sum it over the writer's pT range and keep the
eta axis. For each eta cell we store, summed over all oversampled soft particles:

- ``count``: number of charged particles,
- ``et``: transverse energy,
- ``q_cos``, ``q_sin``: sum of cos(n phi) and sin(n phi) for n = 1, ..., n_harmonics.

The count-weighted sums are exact (count x mean harmonic per cell). The number of oversampled iSS events,
``oversampling``, is inferred from the file itself and stored per event, so that downstream code can
normalize the reference by it.

The output is chunked like the final state hadron parquet files (``{stem}_{i:02}.parquet``), and must be
joined to them on ``event_ID``. The grid definition is stored in the parquet schema metadata.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import typing
from collections.abc import Iterator
from pathlib import Path

import attrs
import awkward as ak
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

CHARGED_PID = 9999
# Columns before the harmonics: pid, pT, pT_err, y, y_err, ET, dNdpTdy, dNdpTdy_err
_N_LEADING_COLUMNS = 8
_COL_PT = 1
_COL_Y = 3
_COL_ET = 5
_COL_DNDPTDY = 6
# Key under which the grid is stored in the parquet schema metadata.
METADATA_KEY = b"jetscape_qn_vector"


@attrs.frozen
class QnGrid:
    """Qn writer grid, as configured by the ``QnVector_*`` XML settings."""

    pt_min: float
    pt_max: float
    n_pt: int
    eta_min: float
    eta_max: float
    n_eta: int
    n_order: int

    @property
    def pt_width(self) -> float:
        return (self.pt_max - self.pt_min) / self.n_pt

    @property
    def eta_width(self) -> float:
        return (self.eta_max - self.eta_min) / self.n_eta

    @property
    def n_columns(self) -> int:
        # Leading columns, (cos, cos_err, sin, sin_err) for n = 1, ..., n_order - 1, and the raw count
        return _N_LEADING_COLUMNS + 4 * (self.n_order - 1) + 1

    def eta_edges(self) -> npt.NDArray[np.float64]:
        return np.linspace(self.eta_min, self.eta_max, self.n_eta + 1)

    def pt_centers(self) -> npt.NDArray[np.float64]:
        return self.pt_min + (np.arange(self.n_pt, dtype=np.float64) + 0.5) * self.pt_width

    def eta_centers(self) -> npt.NDArray[np.float64]:
        return self.eta_min + (np.arange(self.n_eta, dtype=np.float64) + 0.5) * self.eta_width

    def to_dict(self) -> dict[str, float | int]:
        return attrs.asdict(self)

    @classmethod
    def from_header_line(cls, line: str) -> QnGrid:
        """Parse the grid header written by the Qn writer, e.g. ``#\tpTmin\t0\tpTmax\t6\tNpT\t30...``."""
        tokens = line.lstrip("#").split()
        values = dict(zip(tokens[::2], tokens[1::2], strict=False))
        try:
            return cls(
                pt_min=float(values["pTmin"]),
                pt_max=float(values["pTmax"]),
                n_pt=int(values["NpT"]),
                eta_min=float(values["rapmin"]),
                eta_max=float(values["rapmax"]),
                n_eta=int(values["Nrap"]),
                n_order=int(values["Norder"]),
            )
        except KeyError as e:
            msg = f"Qn grid header is missing {e}: {line!r}"
            raise ValueError(msg) from e


def _open(filename: Path) -> typing.TextIO:
    if filename.suffix == ".gz":
        return gzip.open(filename, "rt")
    return filename.open()


def _parse_event_header(line: str) -> tuple[int, float, bool]:
    """Parse ``#\tEvent\t<N>[\tcentrality\t<c>]`` or the closing ``#\tEvent\t<N> End``.

    Returns:
        Event number, centrality (-1 if not written), and whether this is the closing line.
    """
    tokens = line.lstrip("#").split()
    if "End" in tokens:
        return int(tokens[1]), -1.0, True
    centrality = -1.0
    if "centrality" in tokens:
        centrality = float(tokens[tokens.index("centrality") + 1])
    return int(tokens[1]), centrality, False


def reduce_charged_block(
    block: npt.NDArray[np.float64], grid: QnGrid, n_harmonics: int
) -> dict[str, npt.NDArray[np.float64]]:
    """Sum the charged-particle grid of one event over pT.

    Args:
        block: Rows of the charged (PID 9999) grid for one event, shape (n_pt * n_eta, n_columns),
            in writer order (pT outer, eta inner).
        grid: Writer grid.
        n_harmonics: Number of harmonics to keep, n = 1, ..., n_harmonics.
    Returns:
        Per eta cell, summed over all oversampled soft particles: count, et, q_cos and q_sin
        (shape (n_harmonics, n_eta)).
    """
    cells = block.reshape(grid.n_pt, grid.n_eta, grid.n_columns)
    count = cells[:, :, -1]
    out = {"count": count.sum(axis=0)}
    # q_cos(n) = sum over cells of count x mean cos(n phi), which is the exact sum over particles.
    harmonic_cols = _N_LEADING_COLUMNS + 4 * np.arange(n_harmonics)
    out["q_cos"] = np.einsum("pe,pen->ne", count, cells[:, :, harmonic_cols])
    out["q_sin"] = np.einsum("pe,pen->ne", count, cells[:, :, harmonic_cols + 2])
    # ET column is divided by the oversampling; restore the sum here once the oversampling is known.
    out["et_per_sample"] = cells[:, :, _COL_ET].sum(axis=0)
    return out


def infer_oversampling(block: npt.NDArray[np.float64], grid: QnGrid, tolerance: float = 1e-3) -> int:
    """Infer the number of oversampled iSS events from raw counts and dN/dpTdy.

    The writer stores dN/dpTdy = count / oversampling / (dpT deta), so in every occupied cell
    oversampling = count / (dN/dpTdy dpT deta).
    """
    count = block[:, -1]
    density = block[:, _COL_DNDPTDY] * grid.pt_width * grid.eta_width
    occupied = count > 0
    if not np.any(occupied):
        msg = "Cannot infer the oversampling from an empty charged grid"
        raise ValueError(msg)
    ratios = count[occupied] / density[occupied]
    oversampling = round(float(np.median(ratios)))
    if oversampling < 1 or np.max(np.abs(ratios / oversampling - 1.0)) > tolerance:
        msg = f"Inconsistent oversampling in charged grid: ratios in [{np.min(ratios)}, {np.max(ratios)}]"
        raise ValueError(msg)
    return oversampling


def check_grid(block: npt.NDArray[np.float64], grid: QnGrid, tolerance: float = 1e-4) -> None:
    """Check that empty cells report the grid's cell centers, which catches a mismatched grid."""
    cells = block.reshape(grid.n_pt, grid.n_eta, grid.n_columns)
    empty = cells[:, :, -1] == 0
    if not np.any(empty):
        return
    pt_centers, eta_centers = np.meshgrid(grid.pt_centers(), grid.eta_centers(), indexing="ij")
    if not (
        np.allclose(cells[:, :, _COL_PT][empty], pt_centers[empty], atol=tolerance)
        and np.allclose(cells[:, :, _COL_Y][empty], eta_centers[empty], atol=tolerance)
    ):
        msg = "Empty Qn cells do not match the grid centers; check the grid definition"
        raise ValueError(msg)


@attrs.define
class _EventAccumulator:
    event_number: int
    centrality: float
    charged_rows: list[str] = attrs.field(factory=list)


def _iterate_events(f: typing.TextIO, grid: QnGrid | None) -> Iterator[tuple[QnGrid, _EventAccumulator]]:
    """Yield (grid, event) for every event whose charged grid is complete."""
    current: _EventAccumulator | None = None
    charged_prefix = f"{CHARGED_PID} "
    saw_end = False
    for line in f:
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if not tokens:
                continue
            if tokens[0] == "pTmin":
                header_grid = QnGrid.from_header_line(line)
                if grid is not None and grid != header_grid:
                    msg = f"Provided grid {grid} differs from the file header {header_grid}"
                    raise ValueError(msg)
                grid = header_grid
            elif tokens[0] == "Event":
                event_number, centrality, is_end = _parse_event_header(line)
                if current is not None:
                    yield from _finish_event(current, grid)
                current = None
                if is_end:
                    saw_end = True
                    break
                current = _EventAccumulator(event_number=event_number, centrality=centrality)
            continue
        if current is not None and line.startswith(charged_prefix):
            current.charged_rows.append(line)
    if current is not None:
        yield from _finish_event(current, grid)
    if not saw_end:
        logger.warning("Qn file has no closing 'End' line; the job may have stopped early.")


def _finish_event(event: _EventAccumulator, grid: QnGrid | None) -> Iterator[tuple[QnGrid, _EventAccumulator]]:
    if grid is None:
        msg = "No Qn grid in the file header; pass the grid explicitly"
        raise ValueError(msg)
    if len(event.charged_rows) != grid.n_pt * grid.n_eta:
        logger.warning(
            f"Skipping event {event.event_number}: {len(event.charged_rows)} charged rows, "
            f"expected {grid.n_pt * grid.n_eta} (incomplete event)"
        )
        return
    yield grid, event


def read(
    filename: Path | str,
    events_per_chunk: int,
    n_harmonics: int = 4,
    grid: QnGrid | None = None,
) -> Iterator[tuple[QnGrid, ak.Array]]:
    """Read a Qn-vector ASCII file and yield chunks of reduced per-event soft references.

    Args:
        filename: Qn-vector ASCII file (optionally gzipped).
        events_per_chunk: Number of events per chunk. Values <= 0 yield a single chunk.
        n_harmonics: Number of harmonics to keep, n = 1, ..., n_harmonics.
        grid: Writer grid. Only needed for files written without the grid header line.
    Yields:
        The grid and an awkward array with fields event_ID, centrality, oversampling, count, et, q_cos, q_sin.
    """
    filename = Path(filename)
    records: list[dict[str, typing.Any]] = []
    current_grid: QnGrid | None = None
    with _open(filename) as f:
        for event_grid, event in _iterate_events(f, grid):
            if event_grid.n_order - 1 < n_harmonics:
                msg = f"Requested {n_harmonics} harmonics, but the file only has {event_grid.n_order - 1}"
                raise ValueError(msg)
            if current_grid is None:
                current_grid = event_grid
            block = np.array(" ".join(event.charged_rows).split(), dtype=np.float64).reshape(-1, event_grid.n_columns)
            check_grid(block, event_grid)
            oversampling = infer_oversampling(block, event_grid)
            reduced = reduce_charged_block(block, event_grid, n_harmonics)
            records.append(
                {
                    "event_ID": event.event_number,
                    "centrality": event.centrality,
                    "oversampling": oversampling,
                    "count": reduced["count"],
                    "et": reduced["et_per_sample"] * oversampling,
                    "q_cos": reduced["q_cos"],
                    "q_sin": reduced["q_sin"],
                }
            )
            if events_per_chunk > 0 and len(records) == events_per_chunk:
                yield current_grid, _to_array(records)
                records = []
    if records:
        assert current_grid is not None
        yield current_grid, _to_array(records)


def _to_array(records: list[dict[str, typing.Any]]) -> ak.Array:
    return ak.zip(
        {
            "event_ID": ak.from_numpy(np.array([r["event_ID"] for r in records], dtype=np.uint32)),
            "centrality": ak.from_numpy(np.array([r["centrality"] for r in records], dtype=np.float32)),
            "oversampling": ak.from_numpy(np.array([r["oversampling"] for r in records], dtype=np.uint16)),
            "count": ak.from_numpy(np.stack([r["count"] for r in records]).astype(np.float32)),
            "et": ak.from_numpy(np.stack([r["et"] for r in records]).astype(np.float32)),
            "q_cos": ak.from_numpy(np.stack([r["q_cos"] for r in records]).astype(np.float32)),
            "q_sin": ak.from_numpy(np.stack([r["q_sin"] for r in records]).astype(np.float32)),
        },
        depth_limit=1,
    )


def write_parquet(
    arrays: ak.Array, grid: QnGrid, n_harmonics: int, output_filename: Path, compression: str = "zstd"
) -> None:
    """Write one chunk of reduced events, with the grid stored in the schema metadata."""
    table = ak.to_arrow_table(arrays, extensionarray=False)
    metadata = {
        **(table.schema.metadata or {}),
        METADATA_KEY: json.dumps({"grid": grid.to_dict(), "n_harmonics": n_harmonics, "pid": CHARGED_PID}).encode(),
    }
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, output_filename, compression=compression, use_dictionary=True)


def read_parquet_metadata(filename: Path | str) -> dict[str, typing.Any]:
    """Read the Qn grid metadata stored by :func:`write_parquet`."""
    schema: pa.Schema = pq.read_schema(filename)
    if schema.metadata is None or METADATA_KEY not in schema.metadata:
        msg = f"No Qn metadata in {filename}"
        raise ValueError(msg)
    return typing.cast(dict[str, typing.Any], json.loads(schema.metadata[METADATA_KEY]))


def parse_to_parquet(
    base_output_filename: Path | str,
    input_filename: Path | str,
    events_per_chunk: int,
    n_harmonics: int = 4,
    grid: QnGrid | None = None,
    compression: str = "zstd",
) -> list[Path]:
    """Parse a Qn-vector ASCII file into chunked parquet files.

    Chunks are named like the final state hadron parquet files, ``{stem}_{i:02}.parquet``, so that
    chunk i covers the same events when both files were written by the same job.

    Returns:
        Paths of the written parquet files.
    """
    base_output_filename = Path(base_output_filename)
    base_output_filename.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (chunk_grid, arrays) in enumerate(
        read(filename=input_filename, events_per_chunk=events_per_chunk, n_harmonics=n_harmonics, grid=grid)
    ):
        if events_per_chunk > 0:
            output_filename = (base_output_filename.parent / f"{base_output_filename.stem}_{i:02}").with_suffix(
                base_output_filename.suffix
            )
        else:
            output_filename = base_output_filename
        write_parquet(arrays, chunk_grid, n_harmonics, output_filename, compression=compression)
        written.append(output_filename)
    logger.info(f"Wrote {len(written)} Qn parquet file(s).")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a JETSCAPE Qn-vector ASCII file to reduced parquet")
    parser.add_argument("-i", "--input", type=Path, required=True, help="Qn-vector ASCII file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Base output parquet filename")
    parser.add_argument("-n", "--events-per-chunk", type=int, default=50000, help="Events per parquet file")
    parser.add_argument("--n-harmonics", type=int, default=4, help="Harmonics to keep, n = 1..N")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    parse_to_parquet(
        base_output_filename=args.output,
        input_filename=args.input,
        events_per_chunk=args.events_per_chunk,
        n_harmonics=args.n_harmonics,
    )


if __name__ == "__main__":
    main()
