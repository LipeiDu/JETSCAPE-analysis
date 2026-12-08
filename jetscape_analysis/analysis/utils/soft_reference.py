"""Soft reference for scalar-product flow observables: settings, sidecar loading and particle selection.

The analyzer reads the Qn-vector sidecar (written next to the final state hadrons by
:mod:`jetscape_analysis.analysis.reader.parse_qn_vector`), joins it to the hadron events on event_ID, and
uses the per-event reference vectors to fill the scalar-product accumulators. Everything here is plain
numpy so it can be tested without fastjet.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import attrs
import awkward as ak
import numpy as np
import numpy.typing as npt

from jetscape_analysis.analysis.reader import parse_qn_vector
from jetscape_analysis.analysis.utils import cumulant, scalar_product

logger = logging.getLogger(__name__)

HADRONS_LABEL = "final_state_hadrons"
QN_VECTOR_LABEL = "QnVector"
# Charged hadrons used by the hadron v2 observables (e-, mu-, pi+, K+, p+, Sigma+, Sigma-, Xi-, Omega-)
CHARGED_HADRON_PIDS = np.array([11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334])
# Particle-of-interest species (associated_hadron.species): charged hadrons (default) or neutral pions (PHENIX)
POI_SPECIES: dict[str, tuple[int, ...]] = {"charged": tuple(int(p) for p in CHARGED_HADRON_PIDS), "pi0": (111,)}


def qn_vector_path(hadron_path: Path | str) -> Path:
    """Sidecar path for a final state hadrons file, e.g. ``..._final_state_hadrons_00.parquet`` ->
    ``..._QnVector_00.parquet``. Only the last occurrence of the label is replaced."""
    hadron_path = Path(hadron_path)
    if HADRONS_LABEL not in hadron_path.name:
        msg = f"Cannot derive the Qn-vector sidecar from {hadron_path}: no '{HADRONS_LABEL}' in the name"
        raise ValueError(msg)
    return hadron_path.with_name(QN_VECTOR_LABEL.join(hadron_path.name.rsplit(HADRONS_LABEL, 1)))


# Flow observables against a forward soft reference: v<n>_sp_<experiment> (scalar product) and
# v<n>_ep_<experiment> (event plane, Q normalized to unit length). The name sets the harmonic n.
_QN_FLOW_NAME = re.compile(r"v(\d+)_(sp|ep)_")
# Event-plane observables take the plane from the Qn reference ("qn", default) or from the event header
# ("header": only meaningful for precomputed, aligned hydro, where the header angle is the plane).
EVENT_PLANE_SOURCES = ("qn", "header")


def event_plane_source(name: str, block: Mapping[str, Any]) -> str:
    """'qn' or 'header' for an event-plane observable."""
    source = block.get("event_plane", "qn")
    if source not in EVENT_PLANE_SOURCES:
        msg = f"{name}: unknown event_plane {source!r}, expected one of {EVENT_PLANE_SOURCES}"
        raise ValueError(msg)
    return str(source)


def uses_qn_reference(name: str, block: Mapping[str, Any]) -> bool:
    """True for v<n>_sp_ observables and v<n>_ep_ observables whose plane comes from the Qn reference."""
    match = _QN_FLOW_NAME.match(name)
    if match is None:
        return False
    return match.group(2) == "sp" or event_plane_source(name, block) == "qn"


# Per-event column holding the hydro jackknife group of events used by scalar-product observables.
JACKKNIFE_GROUP_COLUMN = "hydro_jackknife_group"


def hydro_source(hadron_path: Path | str) -> str:
    """Name of the JETSCAPE run (job) a hadron file comes from, without the chunk index.

    ``jetscape_PbPb_Run0005_5020_0001_final_state_hadrons_00.parquet`` -> ``jetscape_PbPb_Run0005_5020_0001``.
    Hydro backgrounds never span runs, so (source, hydro index) identifies a hydro.
    """
    name = Path(hadron_path).name
    if HADRONS_LABEL not in name:
        return Path(hadron_path).stem
    return name.rsplit(HADRONS_LABEL, 1)[0].rstrip("_")


@attrs.define
class HydroGrouping:
    """Assigns events to hydro jackknife groups.

    With ``n_reuse_hydro`` unknown, the whole run counts as one hydro. That is conservative: groups are
    coarser, but never split a hydro.
    """

    source: str
    n_reuse_hydro: int | None
    n_groups: int = scalar_product.N_JACKKNIFE_GROUPS
    centrality_conflicts: int = 0
    _centrality: dict[int, float] = attrs.field(factory=dict)

    def group(self, event_id: int, centrality: float | None = None) -> int:
        """Jackknife group of an event. Counts events whose centrality differs from their hydro's first event."""
        if self.n_reuse_hydro is None:
            hydro = 0
        else:
            hydro = scalar_product.hydro_index(event_id, self.n_reuse_hydro)
            if centrality is not None:
                first = self._centrality.setdefault(hydro, float(centrality))
                if abs(first - float(centrality)) > 1e-3:
                    self.centrality_conflicts += 1
        return scalar_product.jackknife_group(self.source, hydro, self.n_groups)


@attrs.frozen
class SPSettings:
    """Configuration of one scalar-product observable."""

    name: str
    pt: tuple[float, float]
    eta_max: float
    # Signed eta windows of the forward subevents A and B. Mirrored (ATLAS, CMS): A = (-hi, -lo), B = (lo, hi).
    # With a resolution_subevent (ALICE): A = trigger_hadron (V0A), B = resolution_subevent (V0C).
    window_a: tuple[float, float]
    window_b: tuple[float, float]
    # Further mirrored |eta| ranges joined to both windows (trigger_hadron.eta as a list of ranges; PHENIX
    # combines RXN_in 1.5-2.8 and MPC 3.1-3.9 on each side). Window A gets (-hi, -lo), B gets (lo, hi).
    extra_ranges: tuple[tuple[float, float], ...] = ()
    harmonic: int = 2
    normalization: scalar_product.Normalization = "none"
    # |eta| < tracker_eta: midrapidity subevent C of a three-subevent reference (CMS, ALICE); None for two.
    tracker_eta: float | None = None
    # Which forward vector each particle is correlated with (see scalar_product.Pairing).
    pairing: scalar_product.Pairing = "opposite"
    # Particles at eta_min <= |eta| < eta_max (associated_hadron.eta as [eta_min, eta_max]; ATLAS PLB 707 slices).
    eta_min: float = 0.0
    # |PDG| codes of the particles of interest (associated_hadron.species)
    pids: tuple[int, ...] = POI_SPECIES["charged"]

    @property
    def fixed_pairing(self) -> bool:
        """Every particle is correlated with A (ALICE 2018)."""
        return self.pairing == "fixed"

    @classmethod
    def header_event_plane(cls, name: str, block: Mapping[str, Any]) -> SPSettings:
        """Particle cuts and harmonic of an event-plane observable measured against the event-header angle.

        The reference fields are unused there; the windows are (0, 0).
        """
        match = _QN_FLOW_NAME.match(name)
        if match is None or match.group(2) != "ep" or event_plane_source(name, block) != "header":
            msg = f"{name} is not an event-plane observable with event_plane: header"
            raise ValueError(msg)
        pt = block["pt"]
        eta_min, eta_max = _particle_eta_range(name, block)
        return cls(
            name=name,
            pt=(float(pt[0]), float(pt[1])),
            eta_max=eta_max,
            eta_min=eta_min,
            pids=_particle_species(name, block),
            window_a=(0.0, 0.0),
            window_b=(0.0, 0.0),
            harmonic=int(match.group(1)),
            normalization="unit",
        )

    @classmethod
    def from_config(cls, name: str, block: Mapping[str, Any]) -> SPSettings:
        """Settings from an observable's config block. The harmonic comes from the name, e.g. 3 for v3_sp_atlas.

        Event-plane observables (v<n>_ep_) use the unit normalization; they must not set reference_normalization.
        """
        match = _QN_FLOW_NAME.match(name)
        if match is None or not uses_qn_reference(name, block):
            msg = f"{name} is not a flow observable with a Qn reference (v<n>_sp_<exp>, or v<n>_ep_<exp> with event_plane qn)"
            raise ValueError(msg)
        if "harmonic" in block:
            msg = f"{name}: the harmonic comes from the observable name; remove the 'harmonic' key"
            raise ValueError(msg)
        normalization: scalar_product.Normalization
        if match.group(2) == "ep":
            if "reference_normalization" in block:
                msg = f"{name}: event-plane observables normalize Q to unit length; remove reference_normalization"
                raise ValueError(msg)
            normalization = "unit"
        else:
            if "event_plane" in block:
                msg = f"{name}: event_plane applies to v<n>_ep_ observables only"
                raise ValueError(msg)
            configured = block.get("reference_normalization", "none")
            if configured not in ("count", "none"):
                msg = f"{name}: unknown reference_normalization {configured!r}"
                raise ValueError(msg)
            normalization = "count" if configured == "count" else "none"
        pt = block["pt"]
        eta_min, eta_max = _particle_eta_range(name, block)
        window, extra_ranges = _forward_ranges(name, block)
        tracker = block.get("tracker_subevent")
        tracker_eta = None if tracker is None else float(tracker["eta"])
        resolution = block.get("resolution_subevent")
        if resolution is None:
            window_a, window_b = scalar_product.mirrored_windows(window)
        else:
            # ALICE: trigger_hadron is the signed window A (V0A), resolution_subevent the other forward
            # window B (V0C). Particles are correlated with A (fixed) or with A and B (average).
            if tracker_eta is None:
                msg = f"{name}: resolution_subevent needs a tracker_subevent (three-subevent resolution)"
                raise ValueError(msg)
            window_a = (float(window[0]), float(window[1]))
            window_b = (float(resolution["eta"][0]), float(resolution["eta"][1]))
        pairing = _pairing(name, block, normalization, tracker_eta)
        return cls(
            name=name,
            pt=(float(pt[0]), float(pt[1])),
            eta_max=eta_max,
            eta_min=eta_min,
            pids=_particle_species(name, block),
            window_a=window_a,
            window_b=window_b,
            extra_ranges=extra_ranges,
            harmonic=int(match.group(1)),
            normalization=normalization,
            tracker_eta=tracker_eta,
            pairing=pairing,
        )


def _forward_ranges(name: str, block: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[tuple[float, float], ...]]:
    """trigger_hadron.eta as (first range, further mirrored ranges); a single [lo, hi] has no further ranges."""
    window = block["trigger_hadron"]["eta"]
    if not isinstance(window[0], (list, tuple)):
        return (float(window[0]), float(window[1])), ()
    # A union of mirrored |eta| ranges: the first sets window_a/b, the rest are joined to both
    if "resolution_subevent" in block:
        msg = f"{name}: a list of trigger_hadron.eta ranges needs mirrored windows (no resolution_subevent)"
        raise ValueError(msg)
    ranges = sorted((float(lo), float(hi)) for lo, hi in window)
    for (_, hi), (lo, _) in itertools.pairwise(ranges):
        if lo < hi:
            msg = f"{name}: trigger_hadron.eta ranges overlap: {window}"
            raise ValueError(msg)
    return ranges[0], tuple(ranges[1:])


def _pairing(
    name: str, block: Mapping[str, Any], normalization: str, tracker_eta: float | None
) -> scalar_product.Pairing:
    """The configured pairing, checked against the geometry (see scalar_product.Pairing)."""
    resolution = block.get("resolution_subevent")
    pairing = block.get("pairing", "opposite" if resolution is None else "fixed")
    if pairing not in scalar_product.PAIRINGS:
        msg = f"{name}: unknown pairing {pairing!r}, expected one of {scalar_product.PAIRINGS}"
        raise ValueError(msg)
    if (pairing in ("fixed", "average")) != (resolution is not None):
        msg = f"{name}: pairing {pairing!r} needs {'a' if resolution is None else 'no'} resolution_subevent"
        raise ValueError(msg)
    if pairing == "full" and (normalization != "unit" or tracker_eta is not None):
        msg = f"{name}: full-window pairing is a two-subevent event-plane method (v<n>_ep_, no tracker_subevent)"
        raise ValueError(msg)
    return cast("scalar_product.Pairing", pairing)


def _particle_eta_range(name: str, block: Mapping[str, Any]) -> tuple[float, float]:
    """|eta| range of the particles: associated_hadron.eta as eta_max, or as [eta_min, eta_max]."""
    eta = block["associated_hadron"]["eta"]
    if isinstance(eta, (list, tuple)):
        lo, hi = float(eta[0]), float(eta[1])
        if not 0 <= lo < hi:
            msg = f"{name}: associated_hadron.eta must be eta_max or [eta_min, eta_max] with 0 <= eta_min < eta_max"
            raise ValueError(msg)
        return lo, hi
    return 0.0, float(eta)


def _particle_species(name: str, block: Mapping[str, Any]) -> tuple[int, ...]:
    """|PDG| codes of the particles of interest from associated_hadron.species (default: charged hadrons)."""
    species = block["associated_hadron"].get("species", "charged")
    if species not in POI_SPECIES:
        msg = f"{name}: unknown associated_hadron.species {species!r}, expected one of {sorted(POI_SPECIES)}"
        raise ValueError(msg)
    return POI_SPECIES[species]


# Multi-particle cumulants against a midrapidity soft reference: v<n>_{two,four}_particle_cumulants_<experiment>
_CUMULANT_NAME = re.compile(r"v(\d+)_(two|four)_particle_cumulants_")
_CUMULANT_ORDER = {"two": 2, "four": 4}


@attrs.frozen
class CumulantSettings:
    """Configuration of one cumulant observable, v_n{2}(pT) or v_n{4}(pT); the name sets n and the order.

    The reference particles are the soft Qn cells within the particles' own acceptance |eta| < eta_max (no
    eta gap), as ALICE and CMS do. The forward ``trigger_hadron`` windows of the scalar product do not apply.
    """

    name: str
    pt: tuple[float, float]
    eta_max: float
    harmonic: int = 2
    eta_min: float = 0.0
    pids: tuple[int, ...] = POI_SPECIES["charged"]
    order: int = 4

    @property
    def reference_eta(self) -> float:
        return self.eta_max

    @classmethod
    def from_config(cls, name: str, block: Mapping[str, Any]) -> CumulantSettings:
        match = _CUMULANT_NAME.match(name)
        if match is None:
            msg = f"{name} is not a cumulant observable (v<n>_two_particle_cumulants_<exp> or v<n>_four_...)"
            raise ValueError(msg)
        for key in ("harmonic", "trigger_hadron"):
            if key in block:
                msg = f"{name}: remove '{key}'; the harmonic comes from the name and the reference is |eta| < associated_hadron.eta"
                raise ValueError(msg)
        pt = block["pt"]
        eta_min, eta_max = _particle_eta_range(name, block)
        if eta_min != 0.0:
            # The reference is |eta| < eta_max of the particles' own acceptance; a slice has no defined reference.
            msg = f"{name}: cumulants need associated_hadron.eta as a single |eta| < eta_max"
            raise ValueError(msg)
        return cls(
            name=name,
            pt=(float(pt[0]), float(pt[1])),
            eta_max=eta_max,
            harmonic=int(match.group(1)),
            pids=_particle_species(name, block),
            order=_CUMULANT_ORDER[match.group(2)],
        )


def cumulant_order(name: str) -> int:
    """2 for ``v<n>_two_particle_cumulants_<exp>``, 4 for ``v<n>_four_particle_cumulants_<exp>``."""
    match = _CUMULANT_NAME.match(name)
    if match is None:
        msg = f"{name} is not a cumulant observable"
        raise ValueError(msg)
    return _CUMULANT_ORDER[match.group(2)]


def is_cumulant_observable(name: str) -> bool:
    """Cumulant observables, e.g. ``v2_four_particle_cumulants_alice`` or ``v2_two_particle_cumulants_cms``."""
    return _CUMULANT_NAME.match(name) is not None


def cumulant_observables(hadron_correlation_config: Mapping[str, Any]) -> dict[str, CumulantSettings]:
    """Settings of the enabled cumulant observables."""
    return {
        name: CumulantSettings.from_config(name, block)
        for name, block in hadron_correlation_config.items()
        if isinstance(block, Mapping) and block.get("enabled", True) and is_cumulant_observable(name)
    }


def is_scalar_product_observable(name: str) -> bool:
    """Scalar-product observables with a forward soft reference, e.g. ``v2_sp_atlas`` or ``v3_sp_atlas``."""
    match = _QN_FLOW_NAME.match(name)
    return match is not None and match.group(2) == "sp"


def is_event_plane_observable(name: str) -> bool:
    """Event-plane flow observables, e.g. ``v2_ep_atlas``, whatever the source of the plane."""
    match = _QN_FLOW_NAME.match(name)
    return match is not None and match.group(2) == "ep"


def sp_observables(hadron_correlation_config: Mapping[str, Any]) -> dict[str, SPSettings]:
    """Settings of the enabled observables with a Qn reference (scalar product, and event plane from Qn)."""
    return {
        name: SPSettings.from_config(name, block)
        for name, block in hadron_correlation_config.items()
        if isinstance(block, Mapping) and block.get("enabled", True) and uses_qn_reference(name, block)
    }


def select_particles(
    pt: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    pid: npt.NDArray[np.int64],
    settings: SPSettings | CumulantSettings,
) -> npt.NDArray[np.bool_]:
    """High-pT particles of the observable's species inside its pT range and eta_min <= |eta| < eta_max."""
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    return (
        (settings.pt[0] < pt)
        & (pt < settings.pt[1])
        & (np.abs(eta) >= settings.eta_min)
        & (np.abs(eta) < settings.eta_max)
        & np.isin(np.abs(np.asarray(pid)), settings.pids)
    )


def _to_2d(array: ak.Array) -> npt.NDArray[np.float64]:
    return np.asarray(ak.to_numpy(ak.to_regular(array, axis=-1)), dtype=np.float64)


@attrs.frozen
class SoftReferenceTable:
    """Per-event reference vectors of the configured observables, indexed by event_ID."""

    event_ids: npt.NDArray[np.int64]
    centrality: npt.NDArray[np.float64]
    oversampling: npt.NDArray[np.float64]
    vectors: dict[str, scalar_product.ReferenceVectors]
    _row: dict[int, int] = attrs.field(alias="row")
    # Four-particle cumulant observables: midrapidity Q_n, Q_2n and M per event
    cumulants: dict[str, cumulant.ReferenceFlow] = attrs.field(factory=dict)

    def row(self, event_id: int) -> int | None:
        """Row of an event, or None if the sidecar has no such event."""
        return self._row.get(int(event_id))

    def reference(self, name: str, row: int) -> tuple[complex, complex, complex | None] | None:
        """(Q_A, Q_B, Q_C) of an observable for one event, or None if the reference is undefined.

        Q_A and Q_B are the forward windows (mirrored: negative and positive eta; fixed pairing: the window the
        particles are correlated with, and the other one); Q_C is the midrapidity subevent of a three-subevent
        reference, or None for two subevents.
        """
        vectors = self.vectors[name]
        if not vectors.valid[row]:
            return None
        q_c = None if vectors.q_c is None else complex(vectors.q_c[row])
        return complex(vectors.q_a[row]), complex(vectors.q_b[row]), q_c

    def full_vector(self, name: str, row: int) -> complex:
        """Full-window vector Q_A + Q_B of an observable for one event (normalized as Q_A and Q_B)."""
        q_full = self.vectors[name].q_full
        assert q_full is not None
        return complex(q_full[row])

    def reference_flow(self, name: str, row: int) -> tuple[complex, complex, float] | None:
        """(Q_n, Q_2n, M) of a cumulant observable for one event, or None if M < 4."""
        flow = self.cumulants[name]
        if not flow.valid[row]:
            return None
        return complex(flow.q_n[row]), complex(flow.q_2n[row]), float(flow.multiplicity[row])


def load_soft_reference(
    path: Path | str,
    observables: Mapping[str, SPSettings],
    cumulants: Mapping[str, CumulantSettings] | None = None,
) -> SoftReferenceTable:
    """Read a Qn-vector sidecar and build the reference vectors of each observable.

    Scalar-product and event-plane observables get forward reference vectors; cumulant observables get the raw
    midrapidity Q_n, Q_2n and multiplicity (no oversampling normalization: the combinatorics need counts).

    Raises:
        ValueError: If a window does not fit the stored grid or a harmonic was not stored.
    """
    path = Path(path)
    metadata = parse_qn_vector.read_parquet_metadata(path)
    grid = parse_qn_vector.QnGrid(**metadata["grid"])
    n_harmonics = int(metadata["n_harmonics"])
    arrays = ak.from_parquet(path)

    count = _to_2d(arrays["count"])
    q_cos = np.asarray(ak.to_numpy(ak.to_regular(ak.to_regular(arrays["q_cos"], axis=2), axis=1)), dtype=np.float64)
    q_sin = np.asarray(ak.to_numpy(ak.to_regular(ak.to_regular(arrays["q_sin"], axis=2), axis=1)), dtype=np.float64)
    oversampling = np.asarray(ak.to_numpy(arrays["oversampling"]), dtype=np.float64)
    event_ids = np.asarray(ak.to_numpy(arrays["event_ID"]), dtype=np.int64)

    vectors = {}
    for name, settings in observables.items():
        if settings.harmonic > n_harmonics:
            msg = f"{name}: harmonic {settings.harmonic} not stored in {path} (n_harmonics = {n_harmonics})"
            raise ValueError(msg)
        edges = grid.eta_edges()
        mask_a = scalar_product.window_mask(edges, settings.window_a)
        mask_b = scalar_product.window_mask(edges, settings.window_b)
        for extra in settings.extra_ranges:
            extra_a, extra_b = scalar_product.mirrored_windows(extra)
            mask_a = mask_a | scalar_product.window_mask(edges, extra_a)
            mask_b = mask_b | scalar_product.window_mask(edges, extra_b)
        masks = (mask_a, mask_b)
        reference = scalar_product.reference_vectors(
            count, q_cos, q_sin, oversampling, masks, settings.harmonic, settings.normalization
        )
        if settings.tracker_eta is not None:
            weights = scalar_product.cell_weights(grid.eta_edges(), settings.tracker_eta)
            q_c, valid_c = scalar_product.tracker_vectors(
                count, q_cos, q_sin, oversampling, weights, settings.harmonic, settings.normalization
            )
            reference = attrs.evolve(reference, q_c=q_c, valid=reference.valid & valid_c)
        vectors[name] = reference

    flows = {}
    for name, cumulant_settings in (cumulants or {}).items():
        cells = cumulant.reference_cells(grid.eta_edges(), cumulant_settings.reference_eta)
        flows[name] = cumulant.reference_flow(count, q_cos, q_sin, cells, cumulant_settings.harmonic)

    if len(np.unique(event_ids)) != len(event_ids):
        logger.warning(f"Duplicate event_IDs in {path}; the last occurrence is used")
    return SoftReferenceTable(
        event_ids=event_ids,
        centrality=np.asarray(ak.to_numpy(arrays["centrality"]), dtype=np.float64),
        oversampling=oversampling,
        vectors=vectors,
        row={int(event_id): i for i, event_id in enumerate(event_ids)},
        cumulants=flows,
    )
