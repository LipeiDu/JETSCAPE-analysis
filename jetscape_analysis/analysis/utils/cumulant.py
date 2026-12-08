"""Two- and four-particle cumulants v_n{2}(pT), v_n{4}(pT) of high-pT particles against a midrapidity soft reference.

Plain numpy functions without ROOT or I/O, used like :mod:`scalar_product`: the analyzer fills additive
accumulators event by event, and the plotting stage forms v_n{4} once they are summed.

Reference particles (RFP) are the soft charged particles of the Qn grid within |eta| < eta_ref, summed over
the Qn writer's pT range: per event, Q_n = sum exp(i n phi), Q_2n and the multiplicity M (raw sums over all
oversampled soft particles). The particles of interest (POI) are high-pT hadrons from the hard sector, so
they never overlap with the RFP and no POI-RFP self-correlation terms arise. Q-cumulants (Bilandzic,
Snellings, Voloshin, PRC 83 (2011) 044913, Eqs. 16, 18 and 32 with m_q = 0):

    <2>  = (|Q_n|^2 - M) / [M(M-1)]
    <4>  = (|Q_n|^4 + |Q_2n|^2 - 2 Re(Q_2n Q_n* Q_n*) - 4(M-2)|Q_n|^2 + 2M(M-3)) / [M(M-1)(M-2)(M-3)]
    <2'> = sum_POI Re(u_n Q_n*) / (m_p M)
    <4'> = sum_POI Re(u_n [|Q_n|^2 Q_n* - Q_n Q_2n* - 2(M-1) Q_n*]) / (m_p M(M-1)(M-2))

with u_n = exp(i n phi) of a POI. Events are averaged with their numbers of combinations as weights (the
denominators above), so every accumulator is a plain sum. POI sums also carry the generator weight; the
reference sums do not, as for the scalar product. Then (CMS PLB 776 (2018) 195, Eqs. 3-5; ALICE JHEP 07
(2018) 103, Eq. 15):

    c_n{4} = <<4>> - 2<<2>>^2,    d_n{4} = <<4'>> - 2<<2'>><<2>>,    v_n{4}(pT) = -d_n{4} / (-c_n{4})^{3/4}
    v_n{2}(pT) = <<2'>> / sqrt(<<2>>)

v_n{4} is undefined where c_n{4} >= 0, v_n{2} where <<2>> <= 0. v_n{2} uses the same accumulators (the
four-particle ones are filled but unused) and no eta gap: the reference is the soft sector alone, so the jet-jet
nonflow in a measured v_n{2} without a gap is absent here. Holes are subtracted from the POI numerators and weights.
Uncertainties use the delete-one-group hydro jackknife of :mod:`scalar_product`.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import attrs
import numpy as np
import numpy.typing as npt

from jetscape_analysis.analysis.utils import scalar_product

# Reference accumulators, in the order of the reference histograms' bins
REFERENCE_KEYS = ("two", "two_weight", "four", "four_weight")
# POI accumulators per pT bin
PARTICLE_KEYS = ("num2", "den2", "num4", "den4")
# Combination weights need at least four reference particles
MIN_REFERENCE_MULTIPLICITY = 4


def reference_cells(eta_edges: npt.NDArray[np.float64], eta_max: float) -> npt.NDArray[np.bool_]:
    """Qn grid cells inside |eta| < eta_max.

    Raises:
        ValueError: If +-eta_max are not cell edges. The combinatorial weights need whole particles, so cells
            are never split.
    """
    edges = np.asarray(eta_edges, dtype=np.float64)
    eta_max = float(eta_max)
    if eta_max <= 0:
        msg = f"Reference |eta| range must be positive, got {eta_max}"
        raise ValueError(msg)
    for value in (eta_max, -eta_max):
        if not np.any(np.abs(edges - value) < scalar_product._EDGE_TOLERANCE):
            msg = f"Cumulant reference edge {value} is not a Qn grid cell edge"
            raise ValueError(msg)
    tolerance = scalar_product._EDGE_TOLERANCE
    return (edges[:-1] > -eta_max - tolerance) & (edges[1:] < eta_max + tolerance)


@attrs.frozen
class ReferenceFlow:
    """Per-event reference Q-vectors of one harmonic n: Q_n, Q_2n and the multiplicity M."""

    q_n: npt.NDArray[np.complex128]
    q_2n: npt.NDArray[np.complex128]
    multiplicity: npt.NDArray[np.float64]

    @property
    def valid(self) -> npt.NDArray[np.bool_]:
        return self.multiplicity >= MIN_REFERENCE_MULTIPLICITY


def reference_flow(
    count: npt.NDArray[np.float64],
    q_cos: npt.NDArray[np.float64],
    q_sin: npt.NDArray[np.float64],
    cells: npt.NDArray[np.bool_],
    harmonic: int,
) -> ReferenceFlow:
    """Sum the Qn grid over the reference cells.

    Args:
        count: Particles per cell, shape (n_events, n_eta).
        q_cos, q_sin: Sums of cos(k phi), sin(k phi) per cell, shape (n_events, n_harmonics, n_eta), k = 1, 2, ...
        cells: Reference cells, from :func:`reference_cells`.
        harmonic: Harmonic n; the grid must hold 2n.
    """
    n_stored = np.asarray(q_cos).shape[1]
    if 2 * harmonic > n_stored:
        msg = f"v{harmonic}{{4}} needs Q_{2 * harmonic}, but the Qn grid holds harmonics up to {n_stored}"
        raise ValueError(msg)

    def summed(k: int) -> npt.NDArray[np.complex128]:
        q = np.asarray(q_cos, dtype=np.float64)[:, k - 1, :] + 1j * np.asarray(q_sin, dtype=np.float64)[:, k - 1, :]
        return q[:, cells].sum(axis=1)

    multiplicity = np.asarray(count, dtype=np.float64)[:, cells].sum(axis=1)
    return ReferenceFlow(q_n=summed(harmonic), q_2n=summed(2 * harmonic), multiplicity=multiplicity)


def reference_correlators(
    q_n: complex | npt.NDArray[np.complex128],
    q_2n: complex | npt.NDArray[np.complex128],
    multiplicity: float | npt.NDArray[np.float64],
) -> dict[str, npt.NDArray[np.float64]]:
    """Per-event sums over distinct RFP pairs and quadruplets, and their numbers of combinations.

    Returns:
        two, two_weight, four, four_weight: <2> = two / two_weight and <4> = four / four_weight per event.
    """
    q = np.asarray(q_n, dtype=np.complex128)
    q2 = np.asarray(q_2n, dtype=np.complex128)
    m = np.asarray(multiplicity, dtype=np.float64)
    abs2 = np.abs(q) ** 2
    four = abs2**2 + np.abs(q2) ** 2 - 2 * (q2 * np.conj(q) * np.conj(q)).real - 4 * (m - 2) * abs2 + 2 * m * (m - 3)
    return {
        "two": abs2 - m,
        "two_weight": m * (m - 1),
        "four": four,
        "four_weight": m * (m - 1) * (m - 2) * (m - 3),
    }


def particle_terms(
    phi: npt.NDArray[np.float64], q_n: complex, q_2n: complex, multiplicity: float, harmonic: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per-POI sums over distinct RFP partners: Re(u_n Q_n*) (pairs) and the quadruplet sum of <4'>.

    Their numbers of combinations are M and M(M-1)(M-2) for every POI of the event.
    """
    u = np.exp(1j * harmonic * np.asarray(phi, dtype=np.float64))
    q = complex(q_n)
    m = float(multiplicity)
    x = abs(q) ** 2 * np.conj(q) - q * np.conj(q_2n) - 2 * (m - 1) * np.conj(q)
    return (u * np.conj(q)).real, (u * x).real


def particle_weights(multiplicity: float) -> tuple[float, float]:
    """Numbers of RFP combinations of one POI in <2'> and <4'>."""
    m = float(multiplicity)
    return m, m * (m - 1) * (m - 2)


def _v4(t: dict[str, npt.NDArray[np.float64]], harmonic_power: float = 0.75) -> npt.NDArray[np.float64]:
    """-d{4} / (-c{4})^{3/4} from summed accumulators; NaN where undefined. Broadcasts over a leading group axis."""
    with np.errstate(divide="ignore", invalid="ignore"):
        reference_ok = (np.asarray(t["two_weight"]) > 0) & (np.asarray(t["four_weight"]) > 0)
        c2 = np.where(reference_ok, t["two"] / np.where(reference_ok, t["two_weight"], 1.0), np.nan)
        c4 = np.where(reference_ok, t["four"] / np.where(reference_ok, t["four_weight"], 1.0), np.nan)
        c = np.asarray(c4 - 2 * c2**2)[..., np.newaxis]
        c2 = np.asarray(c2)[..., np.newaxis]
        den2, den4 = np.asarray(t["den2"]), np.asarray(t["den4"])
        p2 = t["num2"] / np.where(den2 > 0, den2, 1.0)
        p4 = t["num4"] / np.where(den4 > 0, den4, 1.0)
        d = p4 - 2 * p2 * c2
        root = np.power(np.where(c < 0, -c, 1.0), harmonic_power)
        value = -d / root
    return np.where((c < 0) & (den2 > 0) & (den4 > 0), value, np.nan)


def _v2(t: dict[str, npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    """<<2'>> / sqrt(<<2>>) from summed accumulators; NaN where undefined. Broadcasts over a leading group axis."""
    with np.errstate(divide="ignore", invalid="ignore"):
        two_weight = np.asarray(t["two_weight"])
        c2 = np.where(two_weight > 0, t["two"] / np.where(two_weight > 0, two_weight, 1.0), np.nan)
        c2 = np.asarray(c2)[..., np.newaxis]
        den2 = np.asarray(t["den2"])
        p2 = t["num2"] / np.where(den2 > 0, den2, 1.0)
        value = p2 / np.sqrt(np.where(c2 > 0, c2, 1.0))
    return np.where((c2 > 0) & (den2 > 0), value, np.nan)


_ESTIMATORS = {2: _v2, 4: _v4}


def _estimator(order: int):
    if order not in _ESTIMATORS:
        msg = f"Cumulant order must be 2 or 4, got {order}"
        raise ValueError(msg)
    return _ESTIMATORS[order]


def _subtract_holes(
    particles: dict[str, npt.NDArray[np.float64]], holes: dict[str, npt.NDArray[np.float64]] | None
) -> dict[str, npt.NDArray[np.float64]]:
    out = {k: np.asarray(particles[k], dtype=np.float64) for k in PARTICLE_KEYS}
    if holes is not None:
        out = {k: out[k] - np.asarray(holes[k], dtype=np.float64) for k in PARTICLE_KEYS}
    return out


@attrs.frozen
class CumulantResult:
    """v_n{2} or v_n{4}(pT) and the reference cumulants behind it."""

    value: npt.NDArray[np.float64]
    c2: float
    c4: float

    @property
    def cumulant(self) -> float:
        """c_n{4} = <<4>> - 2<<2>>^2."""
        return self.c4 - 2 * self.c2**2


def finalize(
    reference: dict[str, float],
    particles: dict[str, npt.NDArray[np.float64]],
    holes: dict[str, npt.NDArray[np.float64]] | None = None,
    order: int = 4,
) -> CumulantResult:
    """v_n{order}(pT) from the summed accumulators.

    Args:
        reference: Summed REFERENCE_KEYS.
        particles: Summed PARTICLE_KEYS per pT bin.
        holes: Hole contributions per pT bin, subtracted from the particle accumulators.
        order: 2 for v_n{2}, 4 for v_n{4}.
    """
    estimator = _estimator(order)
    t = {k: np.asarray(reference[k], dtype=np.float64) for k in REFERENCE_KEYS}
    t.update(_subtract_holes(particles, holes))
    c2 = float(t["two"] / t["two_weight"]) if t["two_weight"] > 0 else np.nan
    c4 = float(t["four"] / t["four_weight"]) if t["four_weight"] > 0 else np.nan
    return CumulantResult(value=estimator(t), c2=c2, c4=c4)


def jackknife(
    reference: npt.NDArray[np.float64],
    particles: dict[str, npt.NDArray[np.float64]],
    holes: dict[str, npt.NDArray[np.float64]] | None = None,
    order: int = 4,
) -> scalar_product.JackknifeResult:
    """Delete-one-group jackknife of v_n{order} over hydro groups.

    Args:
        reference: REFERENCE_KEYS per group, shape (n_groups, 4).
        particles: PARTICLE_KEYS per group and pT bin, each (n_groups, n_bins).
        holes: The same for holes, subtracted.
        order: 2 for v_n{2}, 4 for v_n{4}.
    Returns:
        As :func:`scalar_product.jackknife`: NaN errors where any leave-one-out estimate is undefined (c_n{4} >= 0,
        or <<2>> <= 0 for v_n{2}) or a bin is empty.
    """
    estimator = _estimator(order)
    ref = np.asarray(reference, dtype=np.float64)
    groups = _subtract_holes(particles, holes)
    if ref.ndim != 2 or ref.shape[1] != len(REFERENCE_KEYS) or any(v.shape[0] != ref.shape[0] for v in groups.values()):
        msg = f"Inconsistent jackknife shapes: reference {ref.shape}, particles {[v.shape for v in groups.values()]}"
        raise ValueError(msg)
    groups.update({k: ref[:, i] for i, k in enumerate(REFERENCE_KEYS)})
    return scalar_product._leave_one_out(estimator, groups, ref[:, 1] > 0)
