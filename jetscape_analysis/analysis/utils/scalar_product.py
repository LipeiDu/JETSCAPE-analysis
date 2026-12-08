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

- ``"unit"``: Q / |Q|, the event-plane direction exp(i n Psi). With it the same formulas give the subevent
  event-plane method, v_n{EP} = <cos n(phi - Psi_opp)> / sqrt(<cos n(Psi_A - Psi_B)>) (ATLAS EPJC 78 (2018) 997).

In all three, the oversampling cancels, so samples with different k can be merged.

The default is ``"none"``, the count-weighted analog of ATLAS Eq. (5) (EPJC 78 (2018) 997, Sec. 4.2), where the
forward-calorimeter flow vector is a tower-ET-weighted sum divided by the fixed number of towers.

Three-subevent reference (CMS, PLB 776 (2018) 195, Eq. 1): with A the forward window opposite the particle,
B the same-side forward window and C a midrapidity subevent,

    v_n{SP} = <Re(u_n Q_A*)> / sqrt(<Re(Q_A Q_B*)> <Re(Q_A Q_C*)> / <Re(Q_B Q_C*)>).

Particles at eta >= 0 use A = the negative-eta window, those at eta < 0 the positive one, so each side has its
own resolution (:func:`three_subevent_resolutions`). C may cover cells partially (:func:`cell_weights`).

Pairings (:data:`Pairing`), i.e. which forward vector a particle is correlated with:

- ``"opposite"``: mirrored windows, the window on the other side in eta (ATLAS, CMS).
- ``"fixed"``: always A (ALICE 2018, A = V0A), with R_A^2 = <ab><ac>/<bc>.
- ``"average"``: both A and B, each with its own three-subevent resolution, averaged
  (ALICE PLB 719 (2013) 18: v_n from V0A and V0C combined). The analyzer fills the particle sum with
  (t_A + t_B)/2 and the "eta < 0" sum with t_B/2, so the three-subevent ratio below gives
  [<t_A>/R_A + <t_B>/R_B] / 2 without a new accumulator.
- ``"full"``: the full-window vector Q_A + Q_B (ATLAS PRC 86 (2012) 014907, "full FCal"), event-plane only. Its
  resolution comes from the subevent one: R_sub = sqrt(<cos n(Psi_A - Psi_B)>), chi_sub from inverting
  R(chi) = sqrt(pi)/2 chi exp(-chi^2/2) [I_0(chi^2/2) + I_1(chi^2/2)], and R_full = R(sqrt(2) chi_sub)
  (:func:`full_event_plane_resolution`, ATLAS Eqs. 7 and 9).

Uncertainties: events that share a hydro background are correlated, so the statistical uncertainty is a
delete-one-group jackknife over hydros. Each hydro goes to one of ``N_JACKKNIFE_GROUPS`` fixed groups
(:func:`jackknife_group`), the accumulators are also filled per group, and :func:`jackknife` forms the
delete-one-group estimates after aggregation. Per-group accumulators stay additive across files.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Literal

import attrs
import numpy as np
import numpy.typing as npt

Normalization = Literal["count", "none", "unit"]
Pairing = Literal["opposite", "fixed", "average", "full"]
PAIRINGS: tuple[str, ...] = ("opposite", "fixed", "average", "full")
_EDGE_TOLERANCE = 1e-6
N_JACKKNIFE_GROUPS = 20


def window_mask(eta_edges: npt.NDArray[np.float64], window: tuple[float, float] | list[float]) -> npt.NDArray[np.bool_]:
    """Select the eta cells of one reference window lo < eta < hi (signed).

    Raises:
        ValueError: If lo >= hi, or an edge is not a Qn grid cell edge.
    """
    lo, hi = float(window[0]), float(window[1])
    if not lo < hi:
        msg = f"Reference window must satisfy lo < hi, got {window}"
        raise ValueError(msg)
    edges = np.asarray(eta_edges, dtype=np.float64)
    for value in (lo, hi):
        if not np.any(np.abs(edges - value) < _EDGE_TOLERANCE):
            msg = f"Reference window edge {value} is not a Qn grid cell edge"
            raise ValueError(msg)
    mask: npt.NDArray[np.bool_] = (edges[:-1] > lo - _EDGE_TOLERANCE) & (edges[1:] < hi + _EDGE_TOLERANCE)
    return mask


def mirrored_windows(window: tuple[float, float] | list[float]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Signed windows (A, B) = ((-hi, -lo), (lo, hi)) of a mirrored window [lo, hi] with 0 <= lo < hi."""
    lo, hi = float(window[0]), float(window[1])
    if not 0 <= lo < hi:
        msg = f"Reference window must satisfy 0 <= lo < hi, got {window}"
        raise ValueError(msg)
    return (-hi, -lo), (lo, hi)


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
    window_a, window_b = mirrored_windows(window)
    return window_mask(eta_edges, window_a), window_mask(eta_edges, window_b)


@attrs.frozen
class ReferenceVectors:
    """Reference flow vectors per event for one harmonic."""

    q_a: npt.NDArray[np.complex128]
    q_b: npt.NDArray[np.complex128]
    valid: npt.NDArray[np.bool_]
    # Midrapidity subevent of a three-subevent reference, if any (see :func:`tracker_vectors`).
    q_c: npt.NDArray[np.complex128] | None = None
    # Full-window vector from the summed windows A + B, same normalization (zero if the sum vanishes).
    q_full: npt.NDArray[np.complex128] | None = None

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
    if normalization not in ("count", "none", "unit"):
        msg = f"Unknown normalization {normalization!r}"
        raise ValueError(msg)
    count = np.asarray(count, dtype=np.float64)
    q = np.asarray(q_cos, dtype=np.float64)[:, harmonic - 1, :].astype(np.complex128)
    q += 1j * np.asarray(q_sin, dtype=np.float64)[:, harmonic - 1, :]
    k = np.asarray(oversampling, dtype=np.float64)
    vectors = [q[:, mask].sum(axis=1) for mask in masks]
    multiplicities = [count[:, mask].sum(axis=1) for mask in masks]
    valid = (multiplicities[0] > 0) & (multiplicities[1] > 0) & (k > 0)
    if normalization == "unit":
        magnitudes = [np.abs(v) for v in vectors]
        valid = valid & (magnitudes[0] > 0) & (magnitudes[1] > 0)
        denominators = [np.where(valid, m, 1.0) for m in magnitudes]
    elif normalization == "count":
        denominators = [np.where(valid, m, 1.0) for m in multiplicities]
    else:
        denominators = [np.where(valid, k, 1.0)] * 2
    full = vectors[0] + vectors[1]
    if normalization == "unit":
        full_denominator = np.abs(full)
    elif normalization == "count":
        full_denominator = multiplicities[0] + multiplicities[1]
    else:
        full_denominator = k
    full_ok = valid & (full_denominator > 0) & (np.abs(full) > 0)
    q_full = np.where(full_ok, full / np.where(full_ok, full_denominator, 1.0), 0.0).astype(np.complex128)
    return ReferenceVectors(
        q_a=vectors[0] / denominators[0], q_b=vectors[1] / denominators[1], valid=valid, q_full=q_full
    )


def cell_weights(eta_edges: npt.NDArray[np.float64], eta_max: float) -> npt.NDArray[np.float64]:
    """Fraction of each eta cell inside |eta| < eta_max.

    Cells fully inside count 1, cells cut by the window edge count the covered fraction (e.g. 0.5 for
    |eta| < 0.75 on a 0.1-wide grid), which reproduces the window on average for a flat dN/deta.
    """
    if eta_max <= 0:
        msg = f"eta_max must be positive, got {eta_max}"
        raise ValueError(msg)
    edges = np.asarray(eta_edges, dtype=np.float64)
    low, high = np.maximum(edges[:-1], -eta_max), np.minimum(edges[1:], eta_max)
    weights: npt.NDArray[np.float64] = np.clip(high - low, 0.0, None) / (edges[1:] - edges[:-1])
    # Snap rounding residue at cell edges (e.g. eta_max = 0.8 on a grid built from -5.2 in 0.1 steps).
    weights[weights < _EDGE_TOLERANCE] = 0.0
    weights[weights > 1.0 - _EDGE_TOLERANCE] = 1.0
    return weights


def tracker_vectors(
    count: npt.NDArray[np.float64],
    q_cos: npt.NDArray[np.float64],
    q_sin: npt.NDArray[np.float64],
    oversampling: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    harmonic: int,
    normalization: Normalization = "none",
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.bool_]]:
    """Midrapidity subevent Q_C per event, from cells weighted by :func:`cell_weights`.

    Same normalizations as :func:`reference_vectors`. Returns Q_C and whether the subevent is non-empty.
    """
    if normalization not in ("count", "none", "unit"):
        msg = f"Unknown normalization {normalization!r}"
        raise ValueError(msg)
    w = np.asarray(weights, dtype=np.float64)
    q = (
        np.asarray(q_cos, dtype=np.float64)[:, harmonic - 1, :]
        + 1j * np.asarray(q_sin, dtype=np.float64)[:, harmonic - 1, :]
    )
    q_c: npt.NDArray[np.complex128] = (q * w).sum(axis=1).astype(np.complex128)
    multiplicity = (np.asarray(count, dtype=np.float64) * w).sum(axis=1)
    k = np.asarray(oversampling, dtype=np.float64)
    valid = (multiplicity > 0) & (k > 0)
    if normalization == "unit":
        valid = valid & (np.abs(q_c) > 0)
        denominator = np.abs(q_c)
    else:
        denominator = multiplicity if normalization == "count" else k
    return (q_c / np.where(valid, denominator, 1.0)).astype(np.complex128), valid


def particle_terms(
    phi: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    q_a: complex,
    q_b: complex,
    harmonic: int,
    fixed: bool = False,
) -> npt.NDArray[np.float64]:
    """Re(u_n Q_opp*) for the high-pT particles of one event.

    Mirrored windows: particles with eta >= 0 are correlated with subevent A (negative eta), particles with
    eta < 0 with B. With ``fixed``, every particle is correlated with A (ALICE: A is V0A, whatever the
    particle's eta).
    """
    phi = np.asarray(phi, dtype=np.float64)
    opposite = np.full(phi.shape, q_a) if fixed else np.where(np.asarray(eta) >= 0, q_a, q_b)
    return (np.exp(1j * harmonic * phi) * np.conj(opposite)).real


def pairing_terms(
    phi: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    q_a: complex,
    q_b: complex,
    harmonic: int,
    pairing: Pairing = "opposite",
    q_full: complex | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Particle terms of one event for a pairing (see the module docstring).

    Returns:
        (terms, mask, second): ``terms`` go to the particle sum; ``second`` (for the particles in ``mask``) go
        to the sum that takes the resolution of B in the three-subevent ratio: the eta < 0 terms with
        ``"opposite"``, t_B/2 of every particle with ``"average"``, nothing otherwise.
    """
    phi = np.asarray(phi, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    u = np.exp(1j * harmonic * phi)
    none = np.zeros(phi.shape, dtype=bool)
    if pairing == "opposite":
        terms = particle_terms(phi, eta, q_a, q_b, harmonic)
        negative = eta < 0
        return terms, negative, terms[negative]
    if pairing == "fixed":
        return particle_terms(phi, eta, q_a, q_b, harmonic, fixed=True), none, np.zeros(0)
    if pairing == "average":
        t_a, t_b = (u * np.conj(q_a)).real, (u * np.conj(q_b)).real
        return 0.5 * (t_a + t_b), np.ones(phi.shape, dtype=bool), 0.5 * t_b
    if pairing == "full":
        if q_full is None:
            msg = "Full-window pairing needs q_full"
            raise ValueError(msg)
        return (u * np.conj(q_full)).real, none, np.zeros(0)
    msg = f"Unknown pairing {pairing!r}, expected one of {PAIRINGS}"
    raise ValueError(msg)


def resolution_from_chi(chi: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
    """Event-plane resolution R(chi) = sqrt(pi)/2 chi exp(-chi^2/2) [I_0(chi^2/2) + I_1(chi^2/2)] (k = 1)."""
    chi = np.asarray(chi, dtype=np.float64)
    x = chi**2 / 2
    return np.asarray(np.sqrt(np.pi) / 2 * chi * (_scaled_bessel(0, x) + _scaled_bessel(1, x)), dtype=np.float64)


_THETA = np.linspace(0.0, np.pi, 4001)
# Trapezoid weights on _THETA (written out: np.trapezoid needs numpy >= 2 and np.trapz is gone there).
_TRAPEZOID = np.full(_THETA.size, _THETA[1] - _THETA[0])
_TRAPEZOID[[0, -1]] *= 0.5


def _scaled_bessel(order: int, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """exp(-x) I_k(x) = (1/pi) int_0^pi exp(x (cos t - 1)) cos(k t) dt, finite for any x >= 0 (no scipy needed).

    The trapezoid rule on this smooth periodic integrand converges exponentially; 4001 nodes give ~1e-15 for x < 500.
    """
    x = np.asarray(x, dtype=np.float64)
    integrand = np.exp(x[..., np.newaxis] * (np.cos(_THETA) - 1.0)) * np.cos(order * _THETA)
    return np.asarray(integrand @ _TRAPEZOID / np.pi, dtype=np.float64)


def chi_from_resolution(resolution: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
    """Invert :func:`resolution_from_chi` by bisection (R rises monotonically from 0 to 1). NaN outside (0, 1)."""
    r = np.asarray(resolution, dtype=np.float64)
    ok = np.isfinite(r) & (r > 0) & (r < 1)
    lo, hi = np.zeros(r.shape), np.full(r.shape, 30.0)
    target = np.where(ok, r, 0.5)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = resolution_from_chi(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def full_event_plane_resolution(mean_product: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
    """Resolution of the full window A + B from <cos n(Psi_A - Psi_B)> (ATLAS PRC 86 (2012) 014907, Eqs. 7, 9).

    R_sub = sqrt(<cos n(Psi_A - Psi_B)>) for each (equal) half, chi_sub = R^-1(R_sub), R_full = R(sqrt(2) chi_sub).
    NaN where the mean product is not in (0, 1).
    """
    product = np.asarray(mean_product, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        r_sub = np.sqrt(np.where(product > 0, product, np.nan))
    return resolution_from_chi(np.sqrt(2.0) * chi_from_resolution(r_sub))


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
    full_window: bool = False,
) -> SPResult:
    """Form v_n{SP} from summed accumulators, subtracting holes from numerator and yield.

    With ``full_window`` (full-window event plane), the denominator is :func:`full_event_plane_resolution`
    of the mean product instead of its square root.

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

    if full_window:
        root = float(full_event_plane_resolution(reference))
        # d ln R_full / d <product>, numerically; NaN propagates if the resolution is undefined.
        step = 1e-6 * reference
        slope = (
            float(full_event_plane_resolution(reference + step)) - float(full_event_plane_resolution(reference - step))
        ) / (2 * step * root)
        value = mean / root
        error = np.sqrt(mean_var / root**2 + value**2 * slope**2 * reference_var)
        return SPResult(value=value, error=error, reference=reference, reference_error=np.sqrt(reference_var))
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
    full_window: bool = False,
) -> npt.NDArray[np.float64]:
    """(numerator / yield) / sqrt(reference_sum / n_reference), NaN where undefined. Broadcasts over groups.

    With ``full_window`` the denominator is the full-window resolution (:func:`full_event_plane_resolution`).
    """
    yield_ = np.asarray(yield_, dtype=np.float64)
    n_reference = np.asarray(n_reference, dtype=np.float64)
    reference = np.asarray(reference_sum, dtype=np.float64) / np.where(n_reference > 0, n_reference, 1.0)
    if full_window:
        resolution = full_event_plane_resolution(reference)
        reference_ok = ((n_reference > 0) & np.isfinite(resolution))[..., np.newaxis]
        root = np.where(reference_ok, np.asarray(resolution)[..., np.newaxis], 1.0)
    else:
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


def three_subevent_resolutions(
    ab: npt.NDArray[np.float64] | float, ac: npt.NDArray[np.float64] | float, bc: npt.NDArray[np.float64] | float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Squared resolutions of the two forward windows from mean products (a: negative eta, b: positive eta).

    Returns (R_pos, R_neg): R_pos = <ab><ac>/<bc> for particles at eta >= 0 (A = a), and
    R_neg = <ab><bc>/<ac> for particles at eta < 0 (A = b). NaN where not positive.
    """
    ab, ac, bc = (np.asarray(x, dtype=np.float64) for x in (ab, ac, bc))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_pos = ab * ac / bc
        r_neg = ab * bc / ac
    return np.where(r_pos > 0, r_pos, np.nan), np.where(r_neg > 0, r_neg, np.nan)


def _ratio_three_subevent(
    numerator: npt.NDArray[np.float64],
    numerator_neg: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    ab_sum: npt.NDArray[np.float64] | float,
    ac_sum: npt.NDArray[np.float64] | float,
    bc_sum: npt.NDArray[np.float64] | float,
    n_reference: npt.NDArray[np.float64] | float,
) -> npt.NDArray[np.float64]:
    """[(numerator - numerator_neg) / sqrt(R_pos) + numerator_neg / sqrt(R_neg)] / yield. Broadcasts over groups.

    A bin without eta < 0 terms (always so with fixed pairing, e.g. ALICE) does not depend on R_neg.
    """
    yield_ = np.asarray(yield_, dtype=np.float64)
    n = np.asarray(n_reference, dtype=np.float64)
    safe_n = np.where(n > 0, n, 1.0)
    r_pos, r_neg = three_subevent_resolutions(
        np.asarray(ab_sum) / safe_n, np.asarray(ac_sum) / safe_n, np.asarray(bc_sum) / safe_n
    )
    r_pos = np.where(n > 0, r_pos, np.nan)[..., np.newaxis]
    r_neg = np.where(n > 0, r_neg, np.nan)[..., np.newaxis]
    numerator = np.asarray(numerator, dtype=np.float64)
    numerator_neg = np.asarray(numerator_neg, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        negative = np.where(numerator_neg != 0, numerator_neg / np.sqrt(r_neg), 0.0)
        value = ((numerator - numerator_neg) / np.sqrt(r_pos) + negative) / np.where(yield_ > 0, yield_, 1.0)
    return np.where(yield_ > 0, value, np.nan)


def finalize_three_subevent(
    numerator: npt.NDArray[np.float64],
    numerator_sumw2: npt.NDArray[np.float64],
    numerator_neg: npt.NDArray[np.float64],
    numerator_neg_sumw2: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    yield_sumw2: npt.NDArray[np.float64],
    references: tuple[float, float, float, float],
    holes: tuple[npt.NDArray[np.float64], ...] | None = None,
    average: bool = False,
) -> SPResult:
    """Three-subevent v_n{SP} from summed accumulators.

    Args:
        numerator: Sum of w Re(u_n Q_A*) over all particles per pT bin; numerator_neg the same for eta < 0.
        numerator_sumw2, numerator_neg_sumw2, yield_sumw2: Sums of squared fills.
        yield_: Sum of w per pT bin.
        references: (sum Re(Q_a Q_b*), sum Re(Q_a Q_c*), sum Re(Q_b Q_c*), number of soft samples).
        holes: Optional (numerator, numerator_sumw2, numerator_neg, numerator_neg_sumw2, yield, yield_sumw2)
            of holes, subtracted from the corresponding particle sums.
        average: Average pairing: the particle sum holds (t_A + t_B)/2 and the "eta < 0" sum t_B/2 of the same
            particles, so the t_A/2 part is not a subset and its sum of squares is bounded by
            2 (numerator_sumw2 + numerator_neg_sumw2) instead of taken as the difference.
    Returns:
        v_n{SP} per bin. The first-order error propagates the numerator and yield only, with the resolutions
        fixed (the hydro jackknife includes the reference). ``reference`` is the mean of R_pos and R_neg, or
        R_pos alone when there are no eta < 0 terms (fixed pairing).
    """
    num, num_var = np.asarray(numerator, dtype=np.float64), np.asarray(numerator_sumw2, dtype=np.float64)
    neg, neg_var = np.asarray(numerator_neg, dtype=np.float64), np.asarray(numerator_neg_sumw2, dtype=np.float64)
    yld, yld_var = np.asarray(yield_, dtype=np.float64), np.asarray(yield_sumw2, dtype=np.float64)
    if holes is not None:
        h_num, h_num_var, h_neg, h_neg_var, h_yld, h_yld_var = (np.asarray(x, dtype=np.float64) for x in holes)
        num, num_var = num - h_num, num_var + h_num_var
        neg, neg_var = neg - h_neg, neg_var + h_neg_var
        yld, yld_var = yld - h_yld, yld_var + h_yld_var
    ab_sum, ac_sum, bc_sum, n = references
    value = _ratio_three_subevent(num, neg, yld, ab_sum, ac_sum, bc_sum, n)
    if n > 0:
        r_pos, r_neg = (float(r) for r in three_subevent_resolutions(ab_sum / n, ac_sum / n, bc_sum / n))
    else:
        r_pos = r_neg = np.nan
    safe_yld = np.where(yld > 0, yld, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        neg_term = np.where(neg_var != 0, neg_var / r_neg, 0.0)
    first_var = 2 * (num_var + neg_var) if average else num_var - neg_var
    variance = (first_var / r_pos + neg_term) / safe_yld**2 + value**2 * yld_var / safe_yld**2
    error = np.where(np.isfinite(value), np.sqrt(np.clip(variance, 0.0, None)), np.nan)
    # Mean squared resolution of the windows in use: R_pos alone if no particle used B.
    reference = 0.5 * (r_pos + r_neg) if np.any(neg != 0) else r_pos
    return SPResult(value=value, error=error, reference=reference, reference_error=np.nan)


def _leave_one_out(
    estimate: Callable[[dict[str, npt.NDArray[np.float64]]], npt.NDArray[np.float64]],
    groups: dict[str, npt.NDArray[np.float64]],
    filled: npt.NDArray[np.bool_],
) -> JackknifeResult:
    """Delete-one-group jackknife of ``estimate`` over per-group accumulators (leading axis = group)."""
    value = estimate({k: v.sum(axis=0) for k, v in groups.items()})
    n_groups = int(np.sum(filled))
    if n_groups < 2:
        return JackknifeResult(value=value, error=np.full_like(value, np.nan), n_groups=n_groups)
    kept = {k: v[filled] for k, v in groups.items()}
    leave_out = estimate({k: v.sum(axis=0) - v for k, v in kept.items()})
    with np.errstate(invalid="ignore"):
        spread = np.sum((leave_out - leave_out.mean(axis=0)) ** 2, axis=0)
    error = np.sqrt((n_groups - 1) / n_groups * spread)
    error = np.where(np.all(np.isfinite(leave_out), axis=0), error, np.nan)
    return JackknifeResult(value=value, error=error, n_groups=n_groups)


def jackknife(
    numerator: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    numerator_holes: npt.NDArray[np.float64] | None = None,
    yield_holes: npt.NDArray[np.float64] | None = None,
    full_window: bool = False,
) -> JackknifeResult:
    """Jackknife v_n{SP} over hydro groups from per-group accumulators (``full_window``: see :func:`finalize`).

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
    return _leave_one_out(
        lambda t: _ratio(t["num"], t["yld"], t["ref_sum"], t["ref_n"], full_window),
        {"num": num, "yld": yld, "ref_sum": ref[:, 0], "ref_n": ref[:, 2]},
        ref[:, 2] > 0,
    )


def jackknife_three_subevent(
    numerator: npt.NDArray[np.float64],
    numerator_neg: npt.NDArray[np.float64],
    yield_: npt.NDArray[np.float64],
    references: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    holes: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
) -> JackknifeResult:
    """Jackknife of the three-subevent v_n{SP} over hydro groups.

    Args:
        numerator, numerator_neg, yield_: Per group and pT bin, shape (n_groups, n_bins), as in
            :func:`finalize_three_subevent`.
        references: Per-group [sum, sum of squares, count] of Re(Q_a Q_b*), Re(Q_a Q_c*) and Re(Q_b Q_c*),
            each of shape (n_groups, 3).
        holes: Optional per-group (numerator, numerator_neg, yield) of holes.
    """
    num, neg, yld = (np.asarray(x, dtype=np.float64) for x in (numerator, numerator_neg, yield_))
    if holes is not None:
        num, neg, yld = num - holes[0], neg - holes[1], yld - holes[2]
    ab, ac, bc = (np.asarray(r, dtype=np.float64) for r in references)
    if (
        num.ndim != 2
        or not (neg.shape == yld.shape == num.shape)
        or any(r.shape != (num.shape[0], 3) for r in (ab, ac, bc))
    ):
        msg = f"Inconsistent jackknife shapes: numerator {num.shape}, references {[r.shape for r in (ab, ac, bc)]}"
        raise ValueError(msg)
    return _leave_one_out(
        lambda t: _ratio_three_subevent(t["num"], t["neg"], t["yld"], t["ab"], t["ac"], t["bc"], t["n"]),
        {"num": num, "neg": neg, "yld": yld, "ab": ab[:, 0], "ac": ac[:, 0], "bc": bc[:, 0], "n": ab[:, 2]},
        ab[:, 2] > 0,
    )
