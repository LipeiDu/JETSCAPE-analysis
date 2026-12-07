"""Scalar-product flow estimator for high-pT particles with a forward soft reference.

Plain numpy functions without ROOT or I/O. The analyzer uses them event by event to fill additive
accumulators, and the plotting stage uses :func:`finalize` once all accumulators are summed:

    v_n{SP}(pT) = [sum_w Re(u_n Q_opp*) / sum_w] / sqrt(<Re(Q_A Q_B*)>)

where u_n = exp(i n phi) of a high-pT particle, Q_opp is the reference vector on the opposite side in
pseudorapidity, sum_w runs over high-pT particles with their generator weights, and <Re(Q_A Q_B*)> is the
unweighted average over soft samples (one per event). Q_A covers the negative-eta window, Q_B the positive one.

The reference vectors come from the reduced Qn-vector arrays (see
:mod:`jetscape_analysis.analysis.reader.parse_qn_vector`): per eta cell, the count and the sums of cos(n phi)
and sin(n phi) over all oversampled soft particles. Two normalizations are supported:

- ``"count"``: Q = sum exp(i n phi) / M, with M the number of particles in the window (normalized flow vector).
- ``"none"``: Q = sum exp(i n phi) / k, with k the number of oversampled iSS events.

In both, the oversampling cancels, so samples with different k can be merged.

The default is ``"none"``, the count-weighted analog of ATLAS Eq. (5) (EPJC 78 (2018) 997, Sec. 4.2), where the
forward-calorimeter flow vector is a tower-ET-weighted sum divided by the fixed number of towers.

Uncertainties: events that share a hydro background are correlated, so the statistical uncertainty is a
delete-one-group jackknife over hydros. Each hydro goes to one of ``N_JACKKNIFE_GROUPS`` fixed groups
(:func:`jackknife_group`), the accumulators are also filled per group, and :func:`jackknife` forms the
delete-one-group estimates after aggregation. Per-group accumulators stay additive across files.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import zlib
from typing import Literal

import attrs
import numpy as np
import numpy.typing as npt

Normalization = Literal["count", "none"]
_EDGE_TOLERANCE = 1e-6
N_JACKKNIFE_GROUPS = 20


def window_masks(
    eta_edges: npt.NDArray[np.float64], window: tuple[float, float] | list[float]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Select the eta cells of the mirrored reference windows.

    Args:
        eta_edges: Cell edges of the Qn grid.
        window: [lo, hi] with 0 <= lo < hi. Subevent A is -hi < eta < -lo, subevent B is lo < eta < hi.
    Returns:
        Masks over cells for subevent A (negative eta) and B (positive eta).
    Raises:
        ValueError: If the window does not fall on cell edges or lies outside the grid.
    """
    lo, hi = float(window[0]), float(window[1])
    if not 0 <= lo < hi:
        msg = f"Reference window must satisfy 0 <= lo < hi, got {window}"
        raise ValueError(msg)
    edges = np.asarray(eta_edges, dtype=np.float64)
    for value in (lo, hi, -lo, -hi):
        if not np.any(np.abs(edges - value) < _EDGE_TOLERANCE):
            msg = f"Reference window edge {value} is not a Qn grid cell edge"
            raise ValueError(msg)
    low_edges, high_edges = edges[:-1], edges[1:]
    mask_b = (low_edges > lo - _EDGE_TOLERANCE) & (high_edges < hi + _EDGE_TOLERANCE)
    mask_a = (low_edges > -hi - _EDGE_TOLERANCE) & (high_edges < -lo + _EDGE_TOLERANCE)
    return mask_a, mask_b


@attrs.frozen
class ReferenceVectors:
    """Reference flow vectors per event for one harmonic."""

    q_a: npt.NDArray[np.complex128]
    q_b: npt.NDArray[np.complex128]
    valid: npt.NDArray[np.bool_]

    def product(self) -> npt.NDArray[np.float64]:
        """Re(Q_A Q_B*) per event (NaN for invalid events)."""
        return np.where(self.valid, (self.q_a * np.conj(self.q_b)).real, np.nan)


def reference_vectors(
    count: npt.NDArray[np.float64],
    q_cos: npt.NDArray[np.float64],
    q_sin: npt.NDArray[np.float64],
    oversampling: npt.NDArray[np.float64],
    masks: tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]],
    harmonic: int,
    normalization: Normalization = "none",
) -> ReferenceVectors:
    """Build the reference vectors of both subevents.

    Args:
        count: Particles per cell, shape (n_events, n_eta).
        q_cos: Sum of cos(n phi) per cell, shape (n_events, n_harmonics, n_eta), harmonics n = 1, 2, ...
        q_sin: Sum of sin(n phi) per cell, same shape as q_cos.
        oversampling: Oversampled iSS events per event, shape (n_events,).
        masks: Cell masks for subevents A and B, from :func:`window_masks`.
        harmonic: Harmonic n.
        normalization: ``"none"`` (default) or ``"count"``, see the module docstring.
    Returns:
        Reference vectors. Events with an empty window are invalid.
    """
    if normalization not in ("count", "none"):
        msg = f"Unknown normalization {normalization!r}"
        raise ValueError(msg)
    count = np.asarray(count, dtype=np.float64)
    q = np.asarray(q_cos, dtype=np.float64)[:, harmonic - 1, :].astype(np.complex128)
    q += 1j * np.asarray(q_sin, dtype=np.float64)[:, harmonic - 1, :]
    k = np.asarray(oversampling, dtype=np.float64)
    vectors = [q[:, mask].sum(axis=1) for mask in masks]
    multiplicities = [count[:, mask].sum(axis=1) for mask in masks]
    valid = (multiplicities[0] > 0) & (multiplicities[1] > 0) & (k > 0)
    if normalization == "count":
        denominators = [np.where(valid, m, 1.0) for m in multiplicities]
    else:
        denominators = [np.where(valid, k, 1.0)] * 2
    return ReferenceVectors(q_a=vectors[0] / denominators[0], q_b=vectors[1] / denominators[1], valid=valid)


def particle_terms(
    phi: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    q_a: complex,
    q_b: complex,
    harmonic: int,
) -> npt.NDArray[np.float64]:
    """Re(u_n Q_opp*) for the high-pT particles of one event.

    Particles with eta >= 0 are correlated with subevent A (negative eta), particles with eta < 0 with B.
    """
    phi = np.asarray(phi, dtype=np.float64)
    opposite = np.where(np.asarray(eta) >= 0, q_a, q_b)
    return (np.exp(1j * harmonic * phi) * np.conj(opposite)).real


@attrs.frozen
class SPResult:
    """Final v_n{SP} per pT bin, with a first-order statistical uncertainty. NaN marks undefined bins."""

    value: npt.NDArray[np.float64]
    error: npt.NDArray[np.float64]
    reference: float
    reference_error: float


def weighted_mean(
    numerator: npt.NDArray[np.float64],
    numerator_sumw2: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    yield_sumw2: npt.NDArray[np.float64],
    numerator_holes: npt.NDArray[np.float64] | None = None,
    numerator_holes_sumw2: npt.NDArray[np.float64] | None = None,
    yield_holes: npt.NDArray[np.float64] | None = None,
    yield_holes_sumw2: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per-bin weighted mean (numerator - holes) / (yield - holes) and its first-order variance.

    The variance treats fills as independent and neglects the numerator-yield covariance. Bins with a
    non-positive yield are NaN. This is also the event-plane v2 of the existing hadron v2 observables.
    """
    num = np.asarray(numerator, dtype=np.float64).copy()
    num_var = np.asarray(numerator_sumw2, dtype=np.float64).copy()
    yld = np.asarray(yield_, dtype=np.float64).copy()
    yld_var = np.asarray(yield_sumw2, dtype=np.float64).copy()
    if numerator_holes is not None:
        num = num - numerator_holes
        num_var = num_var + (numerator_holes_sumw2 if numerator_holes_sumw2 is not None else 0.0)
    if yield_holes is not None:
        yld = yld - yield_holes
        yld_var = yld_var + (yield_holes_sumw2 if yield_holes_sumw2 is not None else 0.0)
    defined = yld > 0
    safe_yld = np.where(defined, yld, 1.0)
    mean = num / safe_yld
    variance = num_var / safe_yld**2 + mean**2 * yld_var / safe_yld**2
    return np.where(defined, mean, np.nan), np.where(defined, variance, np.nan)


def finalize(
    numerator: npt.NDArray[np.float64],
    numerator_sumw2: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    yield_sumw2: npt.NDArray[np.float64],
    reference_sum: float,
    reference_sum2: float,
    n_reference: float,
    numerator_holes: npt.NDArray[np.float64] | None = None,
    numerator_holes_sumw2: npt.NDArray[np.float64] | None = None,
    yield_holes: npt.NDArray[np.float64] | None = None,
    yield_holes_sumw2: npt.NDArray[np.float64] | None = None,
) -> SPResult:
    """Form v_n{SP} from summed accumulators, subtracting holes from numerator and yield.

    Args:
        numerator: Sum of w Re(u_n Q_opp*) per pT bin; numerator_sumw2 is the sum of its squared fills.
        yield_: Sum of w per pT bin; yield_sumw2 is the sum of w^2.
        reference_sum: Sum of Re(Q_A Q_B*) over soft samples; reference_sum2 the sum of its squares.
        n_reference: Number of soft samples.
        numerator_holes, yield_holes: Hole contributions (and their sums of squares), if any.
    Returns:
        v_n{SP} and a first-order uncertainty. It treats events as independent and neglects the
        numerator-yield covariance; resampling hydro backgrounds gives the proper uncertainty.
    """
    mean, mean_var = weighted_mean(
        numerator,
        numerator_sumw2,
        yield_,
        yield_sumw2,
        numerator_holes,
        numerator_holes_sumw2,
        yield_holes,
        yield_holes_sumw2,
    )
    nan = np.full_like(mean, np.nan)
    if n_reference <= 0:
        return SPResult(value=nan, error=nan.copy(), reference=np.nan, reference_error=np.nan)
    reference = reference_sum / n_reference
    reference_var = max(reference_sum2 / n_reference - reference**2, 0.0) / n_reference
    if reference <= 0:
        return SPResult(value=nan, error=nan.copy(), reference=reference, reference_error=np.sqrt(reference_var))

    root = np.sqrt(reference)
    value = mean / root
    error = np.sqrt(mean_var + mean**2 * reference_var / (4 * reference**2)) / root
    return SPResult(value=value, error=error, reference=reference, reference_error=np.sqrt(reference_var))


def hydro_index(event_id: int, n_reuse_hydro: int) -> int:
    """Index of the hydro background of an event within one JETSCAPE run (event IDs start at 1)."""
    if n_reuse_hydro < 1:
        msg = f"n_reuse_hydro must be positive, got {n_reuse_hydro}"
        raise ValueError(msg)
    return (int(event_id) - 1) // int(n_reuse_hydro)


def jackknife_group(source: str, hydro: int, n_groups: int = N_JACKKNIFE_GROUPS) -> int:
    """Stable jackknife group of a hydro background.

    Args:
        source: Identifies the JETSCAPE run the hydro belongs to (hydros never span runs), e.g. "Run0005_0001".
        hydro: Hydro index within that run, from :func:`hydro_index`.
        n_groups: Number of jackknife groups.
    Returns:
        A group in [0, n_groups), the same on every machine and in every process.
    """
    return zlib.crc32(f"{source}:{int(hydro)}".encode()) % n_groups


def _ratio(
    numerator: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    reference_sum: npt.NDArray[np.float64] | float,
    n_reference: npt.NDArray[np.float64] | float,
) -> npt.NDArray[np.float64]:
    """(numerator / yield) / sqrt(reference_sum / n_reference), NaN where undefined. Broadcasts over groups."""
    yield_ = np.asarray(yield_, dtype=np.float64)
    n_reference = np.asarray(n_reference, dtype=np.float64)
    reference = np.asarray(reference_sum, dtype=np.float64) / np.where(n_reference > 0, n_reference, 1.0)
    reference_ok = ((n_reference > 0) & (reference > 0))[..., np.newaxis]
    root = np.sqrt(np.where(reference_ok, reference[..., np.newaxis], 1.0))
    value = np.asarray(numerator, dtype=np.float64) / np.where(yield_ > 0, yield_, 1.0) / root
    return np.where((yield_ > 0) & reference_ok, value, np.nan)


@attrs.frozen
class JackknifeResult:
    """Delete-one-group jackknife of v_n{SP}. NaN marks bins where the jackknife is undefined."""

    value: npt.NDArray[np.float64]
    error: npt.NDArray[np.float64]
    n_groups: int


def jackknife(
    numerator: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    numerator_holes: npt.NDArray[np.float64] | None = None,
    yield_holes: npt.NDArray[np.float64] | None = None,
) -> JackknifeResult:
    """Jackknife v_n{SP} over hydro groups from per-group accumulators.

    Args:
        numerator: Sum of w Re(u_n Q_opp*) per group and pT bin, shape (n_groups, n_bins).
        yield_: Sum of w per group and pT bin, same shape.
        reference: [sum of Re(Q_A Q_B*), sum of squares, count] per group, shape (n_groups, 3).
        numerator_holes, yield_holes: Hole contributions per group and pT bin, subtracted from both.
    Returns:
        The full-sample value and the jackknife error sqrt((G-1)/G sum_g (v_(g) - mean v_(g))^2), where
        v_(g) leaves out group g and G counts the groups holding at least one soft sample. A bin's error
        is NaN if fewer than two groups are filled or any leave-one-out estimate is undefined there.
    """
    num = np.asarray(numerator, dtype=np.float64)
    yld = np.asarray(yield_, dtype=np.float64)
    if numerator_holes is not None:
        num = num - np.asarray(numerator_holes, dtype=np.float64)
    if yield_holes is not None:
        yld = yld - np.asarray(yield_holes, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if num.ndim != 2 or yld.shape != num.shape or ref.shape != (num.shape[0], 3):
        msg = f"Inconsistent jackknife shapes: numerator {num.shape}, yield {yld.shape}, reference {ref.shape}"
        raise ValueError(msg)

    value = _ratio(num.sum(axis=0), yld.sum(axis=0), ref[:, 0].sum(), ref[:, 2].sum())
    filled = ref[:, 2] > 0
    n_groups = int(np.sum(filled))
    if n_groups < 2:
        return JackknifeResult(value=value, error=np.full_like(value, np.nan), n_groups=n_groups)
    num, yld, ref = num[filled], yld[filled], ref[filled]
    leave_out = _ratio(
        num.sum(axis=0) - num, yld.sum(axis=0) - yld, ref[:, 0].sum() - ref[:, 0], ref[:, 2].sum() - ref[:, 2]
    )
    with np.errstate(invalid="ignore"):
        spread = np.sum((leave_out - leave_out.mean(axis=0)) ** 2, axis=0)
    error = np.sqrt((n_groups - 1) / n_groups * spread)
    error = np.where(np.all(np.isfinite(leave_out), axis=0), error, np.nan)
    return JackknifeResult(value=value, error=error, n_groups=n_groups)
