"""Known-input closure test of the high-pT v_n chain, from JETSCAPE-format ASCII files to the plotter's output.

Synthetic events with known flow go through the production code path:

    skim_ascii (hadron Parquet + Qn sidecar, parse_qn_vector) -> analyze_events_STAT -> histogram_results_STAT
    -> hadd of all chunks and tasks -> plot_results_STAT (v_n, hydro-jackknife errors, ratio to a data table)

and the plotter's v_n must recover the input flow within its jackknife errors.

Observables: every v_n block of STAT_5020.yaml (ATLAS v2-v4 SP and EP, CMS v2-v3 SP, ALICE v2-v4 SP, ALICE and CMS
v2{4}), the 2.76 TeV estimators of STAT_2760.yaml (ATLAS full-FCal EP v2-v4, renamed v<n>_ep_atlas_full; ATLAS
|eta| slices; ALICE EP v2-v4, V0A/V0C average; CMS EP, three subevents; CMS v2{2}) and the 200 GeV ones of
STAT_200.yaml (PHENIX pi0 EP; STAR v2{2}, v2{4}), all in one 5.02 TeV configuration (the analysis of these blocks does
not depend on the energy). The blocks are copied as shipped; only centrality, pT range, bins and data change.

The generator
-------------
Each hydro has a centrality, a flow class (soft v_2, v_3, v_4 drawn from two sets, so v_n fluctuates between
hydros), random planes Psi_2, Psi_3, Psi_4, and an oversampling K (2 or 3) shared by its task. Its soft reference is a
JETSCAPE Qn-vector file: Poisson charged particles in each of the 104 eta cells (one pT cell; 2.5 times denser at
|eta| < 1), with dN/dphi ~ 1 + sum_n 2 v_n cos n(phi - Psi_n), summed over K samples per event.

The hard particles of an event come with a pT-hat in [8, 200] GeV, sampled as dN/dln(pT-hat) ~ 1/pT-hat, and a
generator weight w ~ pT-hat^-3 (four orders of magnitude). Their pT follows dN/dpT ~ 1/pT on [9, 32] GeV. A
charged hadron at transverse momentum pT and pseudorapidity eta carries

    v_n^hard = kappa_n * s(pT) * h(pT-hat) * g(|eta|) * v_n^soft(hydro),   with the soft planes,

so the weights change the answer: h rises from 1 to 2 with ln(pT-hat), and the hadron multiplicity too, and the
unweighted mean of h is 21% above the weighted one. g is 1, 0.8 and 0.6 at |eta| < 1, 1-2 and 2-2.5, so each
acceptance and each |eta| slice has its own truth. pi0 at |eta| < 1 carry 0.7 times the charged flow (the PHENIX
particles: a wrong species selection biases either side). Holes (status -1) carry half of that flow in the opposite
direction with 15% of the yield, so hole subtraction changes v_n by +26%. Charged hadrons at 2.5 < |eta| < 3.2,
photons and neutrons carry the opposite flow: selecting them would bias every observable. Hydros at centrality 4.5%
and 40.5% (just outside 5-10% and 30-40% under the analyzer's floor/ceil convention) carry large opposite hard flow:
including them would bias every result.

The truth
---------
With factorized flow and the soft multiplicity independent of the flow class, every estimator converges to

    v_n(pT bin) = kappa_n S_bin H G F_obs * (1 - f r) / (1 - f)

with S_bin the spectrum-weighted mean of s(pT) in the bin, H the weight- and yield-weighted mean of h(pT-hat), G the
yield-weighted mean of g over the acceptance (0.7 for pi0), f = 0.15 and r = -0.5 the hole yield fraction and
relative flow, and F_obs the soft factor of each estimator, averaged over the hydro population (the two flow classes
equally likely, K with the realized fraction of hydros of each centrality class). With R_X = <cos n(Psi_X - Psi)> the
resolution of window X for each (class, K), from a Poisson multiplicity, and <xy> = <R_X R_Y>:

- scalar product (all), v{2}: sqrt(<v^2>)
- event plane, opposite half (ATLAS 5.02, |eta| slices): <v R_A> / sqrt(<ab>)
- event plane, three subevents (CMS 2.76; ALICE 2.76, V0A/V0C average):
  [<v R_A> / sqrt(<ab><ac>/<bc>) + <v R_B> / sqrt(<ab><bc>/<ac>)] / 2
- event plane, full window (ATLAS 2.76 full FCal, PHENIX RXN+MPC): <v R_A+B> / R(sqrt(2) chi_sub), R(chi_sub) = sqrt(<ab>)
- four-particle cumulant: (2<v^2>^2 - <v^4>)^(1/4)

The event-plane formulas agree with a direct simulation of the generator's soft events to its 0.5% precision.

Run ``python tests/test_vn_closure.py --seeds 1 2 3 ...`` for a coverage study over independent samples.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------
# Generator settings
# ---------------------------------------------------------------------------------------------------------------
SQRTS = 5020
HARMONICS = (2, 3, 4)
# Centrality classes of the test, with the hydro centrality value written to the event headers (the analyzer takes
# [floor, ceil] of it), the soft dN/deta per oversampled event (times MIDRAPIDITY_BOOST at |eta| < 1, the reference of
# the cumulants), and the two soft flow values of each harmonic (a hydro takes the first or the second of all three).
CLASSES = {
    (5, 10): {"center": 7.5, "dndeta": 300.0, "v": {2: (0.04, 0.06), 3: (0.04, 0.055), 4: (0.03, 0.04)}},
    (30, 40): {"center": 35.5, "dndeta": 120.0, "v": {2: (0.07, 0.10), 3: (0.05, 0.07), 4: (0.04, 0.05)}},
}
MIDRAPIDITY_BOOST = 2.5
# Hydros just outside the classes ([4, 5] and [40, 41]): large opposite hard flow, must never enter a result.
OUTSIDE = (4.5, 40.5)
OUTSIDE_SOFT = {"dndeta": 200.0, "v": {2: (0.09,), 3: (0.06,), 4: (0.045,)}}
OUTSIDE_KAPPA_SIGN = -1.0
OVERSAMPLING = (2, 3)

# Hard flow over soft flow. The soft v3 and v4 are large (better resolution), the kappas small: the largest hard
# flow has 2 (|v_2| + |v_3| + |v_4|) = 0.99 (in-class) and 0.88 (outside), so dN/dphi stays positive.
KAPPA = {2: 1.7, 3: 0.6, 4: 0.7}
PT_RANGE = (9.0, 32.0)  # hard-particle spectrum dN/dpT ~ 1/pT on this range
PTHAT_RANGE = (8.0, 200.0)
# pT-hat sampled as dN/dln(pT-hat) ~ pT-hat^-PTHAT_SAMPLING_POWER, weighted by w ~ pT-hat^-WEIGHT_POWER: the weighted
# distribution falls as pT-hat^-4, the weights span (200/8)^3 ~ 1.6e4, and 46% of the events are effective.
PTHAT_SAMPLING_POWER = 1.0
WEIGHT_POWER = 3.0
WEIGHT_SCALE = 5.0
POI_PER_EVENT = 48.0  # mean charged hadrons per event at the lowest pT-hat (all eta)
# Charged hadrons: (|eta| from, to, fraction, flow multiplier). The flow falls with |eta|, so every acceptance and
# every |eta| slice has its own truth; the last region lies outside every POI acceptance and carries opposite flow.
ETA_REGIONS = ((0.0, 1.0, 0.45, 1.0), (1.0, 2.0, 0.28, 0.8), (2.0, 2.5, 0.12, 0.6), (2.5, 3.2, 0.15, -1.0))
# pi0 (the PHENIX particles of interest): |eta| < 1, with PI0_FLOW times the flow of the charged hadrons there, so
# taking charged hadrons for pi0 (or the reverse) biases the result
PI0_PER_EVENT = 20.0
PI0_ETA = 1.0
PI0_FLOW = 0.7
NEUTRAL_PER_EVENT = 3.0  # photons and neutrons at |eta| < 2.5, opposite flow: never particles of interest
# Holes: 15% of the yield of each species, with half the flow in the opposite direction
HOLE_FRACTION = 0.15
HOLE_FLOW = -0.5
CHARGED_PIDS = (211, 321, 2212)
PI0_PID = 111
NEUTRAL_PIDS = (22, 2112)
MASS = {211: 0.13957, 321: 0.49368, 2212: 0.93827, 111: 0.13498, 22: 0.0, 2112: 0.93957}

# Observables of the test: the shipped block (configuration, name), the estimator the truth follows, the particles of
# interest (|eta| range, species), and the soft windows the resolution needs (signed eta ranges). The blocks keep
# their shipped names (the plotter recognizes hadron observables by name). The 2.76 TeV and 200 GeV blocks run in the
# 5.02 TeV configuration (their analysis does not depend on the energy), except the 2.76 TeV full-FCal ATLAS event
# plane, v<n>_ep_atlas there as in the 5.02 TeV configuration: it runs on the same events in a second pass with the
# 2.76 TeV configuration ("config"), and is called v<n>_ep_atlas_full in the test.
FCAL = {"a": ((-4.9, -3.2),), "b": ((3.2, 4.9),)}
HF = {"a": ((-5.0, -3.0),), "b": ((3.0, 5.0),), "c": ((-0.8, 0.8),)}
V0 = {"a": ((2.8, 5.1),), "b": ((-3.7, -1.7),), "c": ((-0.8, 0.8),)}
RXN_MPC = {"a": ((-2.8, -1.5), (-3.9, -3.1)), "b": ((1.5, 2.8), (3.1, 3.9))}
OBSERVABLES = {
    # 5.02 TeV
    **{f"v{n}_sp_atlas": {"source": (5020, f"v{n}_sp_atlas"), "method": "sp", "eta": (0.0, 2.5)} for n in HARMONICS},
    **{f"v{n}_ep_atlas": {"source": (5020, f"v{n}_ep_atlas"), "method": "ep", "eta": (0.0, 2.5), "windows": FCAL} for n in HARMONICS},
    **{f"v{n}_sp_cms": {"source": (5020, f"v{n}_sp_cms"), "method": "sp", "eta": (0.0, 1.0)} for n in (2, 3)},
    **{f"v{n}_sp_alice": {"source": (5020, f"v{n}_sp_alice"), "method": "sp", "eta": (0.0, 0.8)} for n in HARMONICS},
    "v2_four_particle_cumulants_alice": {"source": (5020, "v2_four_particle_cumulants_alice"), "method": "c4", "eta": (0.0, 0.8)},
    "v2_four_particle_cumulants_cms": {"source": (5020, "v2_four_particle_cumulants_cms"), "method": "c4", "eta": (0.0, 1.0)},
    # 2.76 TeV
    **{f"v{n}_ep_atlas_full": {"source": (2760, f"v{n}_ep_atlas"), "config": 2760, "method": "ep_full", "eta": (0.0, 2.5), "windows": FCAL} for n in HARMONICS},
    "v2_ep_atlas_eta_0_1": {"source": (2760, "v2_ep_atlas_eta_0_1"), "method": "ep", "eta": (0.0, 1.0), "windows": FCAL},
    "v2_ep_atlas_eta_1_2": {"source": (2760, "v2_ep_atlas_eta_1_2"), "method": "ep", "eta": (1.0, 2.0), "windows": FCAL},
    "v2_ep_atlas_eta_2_2p5": {"source": (2760, "v2_ep_atlas_eta_2_2p5"), "method": "ep", "eta": (2.0, 2.5), "windows": FCAL},
    **{f"v{n}_ep_alice": {"source": (2760, f"v{n}_ep_alice"), "method": "ep3", "eta": (0.0, 0.8), "windows": V0} for n in HARMONICS},
    "v2_ep_cms": {"source": (2760, "v2_ep_cms"), "method": "ep3", "eta": (0.0, 0.8), "windows": HF},
    "v2_two_particle_cumulants_cms": {"source": (2760, "v2_two_particle_cumulants_cms"), "method": "c2", "eta": (0.0, 0.8)},
    # 200 GeV
    "v2_ep_pi0_phenix": {"source": (200, "v2_ep_pi0_phenix"), "method": "ep_full", "eta": (0.0, 0.35), "species": "pi0", "windows": RXN_MPC},
    "v2_four_particle_cumulants_star": {"source": (200, "v2_four_particle_cumulants_star"), "method": "c4", "eta": (0.0, 1.3)},
    "v2_two_particle_cumulants_star": {"source": (200, "v2_two_particle_cumulants_star"), "method": "c2", "eta": (0.0, 1.3)},
}
CONFIGS = sorted({spec.get("config", SQRTS) for spec in OBSERVABLES.values()}, reverse=True)
BINS = [10.0, 14.0, 20.0, 30.0]
QN_GRID = {"pTmin": 0, "pTmax": 6, "NpT": 1, "rapmin": -5.2, "rapmax": 5.2, "Nrap": 104, "Norder": 5}
CELL = 0.1
N_HARMONICS_WRITTEN = QN_GRID["Norder"] - 1
ETA_EDGES = QN_GRID["rapmin"] + np.arange(QN_GRID["Nrap"] + 1) * CELL
ETA_CENTERS = 0.5 * (ETA_EDGES[:-1] + ETA_EDGES[1:])
CELL_MULTIPLICITY = np.where(np.abs(ETA_CENTERS) < 1.0, MIDRAPIDITY_BOOST, 1.0)  # relative dN/deta per cell


def _log_fraction(pthat):
    return np.log(np.asarray(pthat) / PTHAT_RANGE[0]) / np.log(PTHAT_RANGE[1] / PTHAT_RANGE[0])


def s_of_pt(pt):
    """pT dependence of the hard flow: 1 at 9 GeV, 0.8 at 32 GeV."""
    return 1.0 - 0.2 * (np.asarray(pt) - PT_RANGE[0]) / (PT_RANGE[1] - PT_RANGE[0])


def h_of_pthat(pthat):
    """pT-hat dependence of the hard flow: 1 at 8 GeV, 2 at 200 GeV."""
    return 1.0 + _log_fraction(pthat)


def u_of_pthat(pthat):
    """pT-hat dependence of the hard multiplicity: 1 at 8 GeV, 2 at 200 GeV."""
    return 1.0 + _log_fraction(pthat)


def weight_of_pthat(pthat):
    return WEIGHT_SCALE * (np.asarray(pthat) / PTHAT_RANGE[0]) ** -WEIGHT_POWER


def sample_pthat(rng) -> float:
    """pT-hat with dN/dln(pT-hat) ~ pT-hat^-PTHAT_SAMPLING_POWER on PTHAT_RANGE."""
    a = PTHAT_SAMPLING_POWER
    ratio = PTHAT_RANGE[1] / PTHAT_RANGE[0]
    x = (1 - rng.uniform() * (1 - ratio**-a)) ** (-1 / a)
    return float(PTHAT_RANGE[0] * x)


# ---------------------------------------------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------------------------------------------
def _bessel_i(order: int, x):
    """Modified Bessel function I_0 or I_1 by its power series (the arguments here are below ~10)."""
    x = np.asarray(x, dtype=np.float64)
    term = np.ones_like(x) if order == 0 else x / 2
    total = np.zeros_like(x)
    for j in range(200):
        total = total + term
        term = term * (x / 2) ** 2 / ((j + 1) * (j + 1 + order))
    return total


def resolution(chi):
    """<cos n(Psi_window - Psi)> of a window with chi = v sqrt(M) (Gaussian limit; checked against a direct
    simulation of Poisson windows to 1e-3)."""
    x = np.asarray(chi, dtype=np.float64) ** 2 / 2
    return np.sqrt(np.pi) / 2 * np.asarray(chi) * np.exp(-x) * (_bessel_i(0, x) + _bessel_i(1, x))


def inverse_resolution(r: float) -> float:
    """chi with resolution(chi) = r, by bisection (resolution rises from 0 to 1)."""
    lo, hi = 0.0, 1.0
    while resolution(hi) < r:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if resolution(mid) < r else (lo, mid)
    return 0.5 * (lo + hi)


def mean_resolution(v: float, mean_multiplicity: float) -> float:
    """Resolution averaged over a Poisson window multiplicity."""
    m = np.arange(max(0, int(mean_multiplicity - 12 * np.sqrt(mean_multiplicity))), int(mean_multiplicity + 12 * np.sqrt(mean_multiplicity)) + 1)
    log_p = m * np.log(mean_multiplicity) - mean_multiplicity - np.array([np.sum(np.log(np.arange(1, k + 1))) for k in m])
    p = np.exp(log_p)
    return float(np.sum(p * resolution(v * np.sqrt(m))) / np.sum(p))


def window_multiplicity(ranges, dndeta: float, oversampling: int) -> float:
    """Mean soft count of a window (signed eta ranges on Qn cell edges) in one event."""
    lo, hi = ETA_EDGES[:-1], ETA_EDGES[1:]
    mask = np.zeros(len(lo), dtype=bool)
    for a, b in ranges:
        mask |= (lo > a - 1e-6) & (hi < b + 1e-6)
    return float(oversampling * dndeta * CELL * CELL_MULTIPLICITY[mask].sum())


def spectrum_factor(lo: float, hi: float) -> float:
    """Mean of s(pT) over the 1/pT spectrum in [lo, hi]."""
    a, b = PT_RANGE
    slope = -0.2 / (b - a)
    intercept = 1.0 - slope * a
    return intercept + slope * (hi - lo) / np.log(hi / lo)


def pthat_factor(weighted: bool = True) -> float:
    """Mean of h(pT-hat) over hadrons: sampled pT-hat distribution, hadron multiplicity u(pT-hat), and (if weighted)
    the generator weight."""
    log_pthat = np.linspace(np.log(PTHAT_RANGE[0]), np.log(PTHAT_RANGE[1]), 200001)
    pthat = np.exp(log_pthat)
    density = pthat**-PTHAT_SAMPLING_POWER * u_of_pthat(pthat) * (weight_of_pthat(pthat) if weighted else 1.0)
    return float(np.sum(density * h_of_pthat(pthat)) / np.sum(density))


def acceptance_factor(eta: tuple[float, float], species: str = "charged") -> float:
    """Yield-weighted mean flow multiplier of the particles of interest at eta[0] <= |eta| < eta[1]."""
    if species == "pi0":
        assert eta[1] <= PI0_ETA
        return PI0_FLOW
    num = den = 0.0
    for lo, hi, fraction, multiplier in ETA_REGIONS:
        density = fraction / (hi - lo) * max(0.0, min(hi, eta[1]) - max(lo, eta[0]))
        num += density * multiplier
        den += density
    return num / den


def _population(centrality, harmonic: int, k_fractions: dict | None):
    """(probability, soft v_n, K) over the hydros of a class: the two flow values equally likely, K at its fraction."""
    values = CLASSES[centrality]["v"][harmonic]
    fractions = k_fractions or {k: 1 / len(OVERSAMPLING) for k in OVERSAMPLING}
    return [(p / len(values), v, k) for v in values for k, p in fractions.items() if p > 0]


def soft_factor(observable: str, centrality: tuple[int, int], k_fractions: dict | None = None) -> float:
    """Soft factor F of the truth: what the observable's estimator gives for hard flow proportional to the soft flow
    of each hydro. k_fractions: fraction of the class's hydros at each oversampling K (fixed per task by the layout);
    default equal fractions."""
    spec = OBSERVABLES[observable]
    method = spec["method"]
    harmonic = int(observable[1])
    values = np.array(CLASSES[centrality]["v"][harmonic])
    if method in ("sp", "c2"):
        return float(np.sqrt(np.mean(values**2)))
    if method == "c4":
        return float((2 * np.mean(values**2) ** 2 - np.mean(values**4)) ** 0.25)
    dndeta = CLASSES[centrality]["dndeta"]
    windows = spec["windows"]
    terms = []
    for p, v, k in _population(centrality, harmonic, k_fractions):
        r = {w: mean_resolution(v, window_multiplicity(ranges, dndeta, k)) for w, ranges in windows.items()}
        if method == "ep_full":
            r["full"] = mean_resolution(v, window_multiplicity(windows["a"] + windows["b"], dndeta, k))
        terms.append((p, v, r))

    def mean(f):
        return sum(p * f(v, r) for p, v, r in terms)

    ab = mean(lambda v, r: r["a"] * r["b"])
    if method == "ep":
        # Opposite half, two-subevent resolution sqrt<cos n(Psi_A - Psi_B)> (mirrored windows: A and B alike)
        return float(mean(lambda v, r: v * r["a"]) / np.sqrt(ab))
    if method == "ep3":
        # Three subevents: particles correlated with A take sqrt(<ab><ac>/<bc>), with B sqrt(<ab><bc>/<ac>); half each
        # (opposite pairing: eta >= 0 with A; average pairing: (A + B) / 2 for every particle)
        ac, bc = mean(lambda v, r: r["a"] * r["c"]), mean(lambda v, r: r["b"] * r["c"])
        return float(0.5 * (mean(lambda v, r: v * r["a"]) / np.sqrt(ab * ac / bc) + mean(lambda v, r: v * r["b"]) / np.sqrt(ab * bc / ac)))
    if method == "ep_full":
        # Plane of A + B, corrected by R(sqrt(2) chi_sub) with R(chi_sub) = sqrt<cos n(Psi_A - Psi_B)>
        return float(mean(lambda v, r: v * r["full"]) / resolution(np.sqrt(2) * inverse_resolution(np.sqrt(ab))))
    msg = f"No truth for {observable}"
    raise ValueError(msg)


def hole_factor(subtracted: bool = True) -> float:
    return (1 - HOLE_FRACTION * HOLE_FLOW) / (1 - HOLE_FRACTION) if subtracted else 1.0


def truth(
    observable: str,
    centrality: tuple[int, int],
    weighted: bool = True,
    subtracted: bool = True,
    k_fractions: dict | None = None,
) -> np.ndarray:
    """Expected v_n per pT bin of an observable (k_fractions: see soft_factor)."""
    spec = OBSERVABLES[observable]
    harmonic = int(observable[1])
    bins = np.array(BINS)
    pt_part = np.array([spectrum_factor(lo, hi) for lo, hi in zip(bins[:-1], bins[1:], strict=True)])
    return (
        KAPPA[harmonic]
        * pt_part
        * pthat_factor(weighted)
        * acceptance_factor(spec["eta"], spec.get("species", "charged"))
        * soft_factor(observable, centrality, k_fractions)
        * hole_factor(subtracted)
    )


# ---------------------------------------------------------------------------------------------------------------
# Event generation
# ---------------------------------------------------------------------------------------------------------------
def _sample_phi(rng, v, psi):
    """Azimuths from 1 + sum_n 2 v_n cos n(phi - psi_n), per particle (v: {n: array}, broadcast)."""
    arrays = np.broadcast_arrays(*(np.asarray(v[n], dtype=np.float64) for n in HARMONICS))
    v = dict(zip(HARMONICS, arrays, strict=True))
    size = arrays[0].size
    phi = np.empty(size)
    todo = np.arange(size)
    envelope = 1 + 2 * sum(np.abs(v[n]) for n in HARMONICS)
    assert np.all(envelope < 2), "flow too large: dN/dphi must stay positive"
    while todo.size:
        candidate = rng.uniform(0, 2 * np.pi, todo.size)
        density = 1 + sum(2 * v[n][todo] * np.cos(n * (candidate - psi[n])) for n in HARMONICS)
        accept = rng.uniform(0, envelope[todo]) < density
        phi[todo[accept]] = candidate[accept]
        todo = todo[~accept]
    return phi


def make_hydros(rng, n_per_class: int, n_outside: int) -> list[dict]:
    hydros = []
    for centrality, settings in CLASSES.items():
        for _ in range(n_per_class):
            k = int(rng.integers(len(settings["v"][2])))
            hydros.append(
                {
                    "centrality": centrality,
                    "center": settings["center"],
                    "dndeta": settings["dndeta"],
                    "v": {n: settings["v"][n][k] for n in HARMONICS},
                    "kappa_sign": 1.0,
                }
            )
    for i in range(n_outside):
        hydros.append(
            {
                "centrality": None,
                "center": OUTSIDE[i % len(OUTSIDE)],
                "dndeta": OUTSIDE_SOFT["dndeta"],
                "v": {n: OUTSIDE_SOFT["v"][n][0] for n in HARMONICS},
                "kappa_sign": OUTSIDE_KAPPA_SIGN,
            }
        )
    order = rng.permutation(len(hydros))
    hydros = [hydros[i] for i in order]
    for hydro in hydros:
        hydro["psi"] = {n: rng.uniform(0, 2 * np.pi / n) for n in HARMONICS}
    return hydros


_PHI_GRID = np.linspace(0.0, 2 * np.pi, 8193)


def _sample_phi_common(rng, n, v, psi):
    """n azimuths with common flow, by inverting the tabulated cumulative distribution (piecewise linear on 8192
    intervals: the sampled v_n are exact to ~1e-7)."""
    g = _PHI_GRID
    cdf = g + sum(2 * v[m] / m * (np.sin(m * (g - psi[m])) + np.sin(m * psi[m])) for m in HARMONICS)
    return np.interp(rng.uniform(0.0, 2 * np.pi, n), cdf, g)


def _soft_event(rng, hydro, oversampling):
    """Per-cell count and sum of cos(n phi), sin(n phi) (n = 1..N_HARMONICS_WRITTEN) of one event's soft sample."""
    n_cells = QN_GRID["Nrap"]
    counts = rng.poisson(oversampling * hydro["dndeta"] * CELL * CELL_MULTIPLICITY)
    phi = _sample_phi_common(rng, int(counts.sum()), hydro["v"], hydro["psi"])
    cell = np.repeat(np.arange(n_cells), counts)
    # Optional twist (degenerate-input test): the soft planes at eta < 0 rotated by this angle
    phi = phi + hydro.get("twist", 0.0) * (ETA_CENTERS[cell] < 0)
    z = np.exp(1j * phi)
    powers = [z]
    for _ in range(N_HARMONICS_WRITTEN - 1):
        powers.append(powers[-1] * z)
    q_cos = np.array([np.bincount(cell, p.real, n_cells) for p in powers])
    q_sin = np.array([np.bincount(cell, p.imag, n_cells) for p in powers])
    return counts, q_cos, q_sin


def _flowing(rng, hydro, pthat, pt, multiplier):
    """Azimuths with v_n = kappa_n s(pT) h(pT-hat) v_n^soft times the multiplier (per particle), the soft planes."""
    scale = multiplier * hydro["kappa_sign"] * s_of_pt(pt) * h_of_pthat(pthat)
    return _sample_phi(rng, {n: KAPPA[n] * scale * hydro["v"][n] for n in HARMONICS}, hydro["psi"])


def _hard_particles(rng, hydro, pthat, mean_count, flow_scale):
    """Charged hadrons (shower, or holes with flow_scale = HOLE_FLOW): pT, eta, phi, pid."""
    n = rng.poisson(mean_count * u_of_pthat(pthat))
    pt = np.exp(rng.uniform(np.log(PT_RANGE[0]), np.log(PT_RANGE[1]), n))
    region = rng.choice(len(ETA_REGIONS), n, p=[r[2] for r in ETA_REGIONS])
    lo = np.array([r[0] for r in ETA_REGIONS])[region]
    hi = np.array([r[1] for r in ETA_REGIONS])[region]
    eta = rng.uniform(lo, hi) * rng.choice((-1.0, 1.0), n)
    multiplier = flow_scale * np.array([r[3] for r in ETA_REGIONS])[region]
    phi = _flowing(rng, hydro, pthat, pt, multiplier)
    pid = rng.choice(CHARGED_PIDS, n) * rng.choice((-1, 1), n)
    return pt, eta, phi, pid


def _pi0_particles(rng, hydro, pthat, mean_count, flow_scale):
    """pi0 (shower, or holes): |eta| < PI0_ETA, PI0_FLOW times the charged-hadron flow there."""
    n = rng.poisson(mean_count * u_of_pthat(pthat))
    pt = np.exp(rng.uniform(np.log(PT_RANGE[0]), np.log(PT_RANGE[1]), n))
    eta = rng.uniform(-PI0_ETA, PI0_ETA, n)
    phi = _flowing(rng, hydro, pthat, pt, flow_scale * PI0_FLOW)
    return pt, eta, phi, np.full(n, PI0_PID)


def _neutral_particles(rng, hydro, pthat):
    """Photons and neutrons with the opposite flow: no observable may select them."""
    n = rng.poisson(NEUTRAL_PER_EVENT)
    pt = np.exp(rng.uniform(np.log(PT_RANGE[0]), np.log(PT_RANGE[1]), n))
    eta = rng.uniform(-2.5, 2.5, n)
    phi = _flowing(rng, hydro, pthat, pt, -1.0)
    return pt, eta, phi, rng.choice(NEUTRAL_PIDS, n)


def _particle_lines(start, pt, eta, phi, pid, status):
    lines = []
    for i, (p, e, f, q) in enumerate(zip(pt, eta, phi, pid, strict=True), start=start):
        px, py, pz = p * np.cos(f), p * np.sin(f), p * np.sinh(e)
        energy = np.sqrt(px * px + py * py + pz * pz + MASS[abs(int(q))] ** 2)
        lines.append(f"{i} {int(q)} {status} {energy:.9g} {px:.9g} {py:.9g} {pz:.9g} {e:.9g} {f:.9g}")
    return lines


def write_task(rng, directory: Path, stem: str, hydros: list[dict], n_reuse_hydro: int, oversampling: int) -> None:
    """One JETSCAPE job: hadron ASCII file and Qn-vector ASCII file, n_reuse_hydro events per hydro."""
    hadron_lines = ["#\tJETSCAPE_FINAL_STATE\tv2\t|\tN\tpid\tstatus\tE\tPx\tPy\tPz\tEta\tPhi"]
    grid = "\t".join(f"{k}\t{v}" for k, v in QN_GRID.items())
    qn_lines = [
        "#\tJETSCAPE_FINAL_STATE\tQnVector\t",
        f"#\t{grid}",
        "#\tPID of Charged particle 9999 \t y(Charged) = pseudo-rapidity \t y(PID) = rapidity\t",
        "#\tpid\tpT\tpT_err\ty\ty_err\tET\tdNdpTdy\tdNdpTdy_err\tvncos\tvncos_err\tvnsin\tvnsin_err\tdN",
    ]
    pt_center = 0.5 * (QN_GRID["pTmin"] + QN_GRID["pTmax"])
    pt_width = QN_GRID["pTmax"] - QN_GRID["pTmin"]
    event_id = 0
    for hydro in hydros:
        for _ in range(n_reuse_hydro):
            event_id += 1
            pthat = sample_pthat(rng)
            weight = float(weight_of_pthat(pthat))
            particles = [
                (_hard_particles(rng, hydro, pthat, POI_PER_EVENT, 1.0), 0),
                (_pi0_particles(rng, hydro, pthat, PI0_PER_EVENT, 1.0), 0),
                (_neutral_particles(rng, hydro, pthat), 0),
                (_hard_particles(rng, hydro, pthat, HOLE_FRACTION * POI_PER_EVENT, HOLE_FLOW), -1),
                (_pi0_particles(rng, hydro, pthat, HOLE_FRACTION * PI0_PER_EVENT, HOLE_FLOW), -1),
            ]
            lines = []
            for kinematics, status in particles:
                lines += _particle_lines(len(lines), *kinematics, status=status)
            hadron_lines.append(
                f"#\tEvent\t{event_id}\tweight\t{weight:.9g}\tEPangle\t0\tN_hadrons\t{len(lines)}"
                f"\tcentrality\t{hydro['center']}\tpt_hat\t{pthat:.9g}"
            )
            hadron_lines.extend(lines)

            counts, q_cos, q_sin = _soft_event(rng, hydro, oversampling)
            qn_lines.append(f"#\tEvent\t{event_id}\tcentrality\t{hydro['center']:.6f}")
            safe = np.where(counts > 0, counts, 1)
            rows = np.zeros((QN_GRID["Nrap"], 9 + 4 * N_HARMONICS_WRITTEN))
            rows[:, 0] = 9999
            rows[:, 1] = pt_center
            rows[:, 3] = ETA_CENTERS
            rows[:, 6] = counts / oversampling / (pt_width * CELL)
            rows[:, 8:-1:4] = (q_cos / safe).T
            rows[:, 10:-1:4] = (q_sin / safe).T
            rows[:, -1] = counts
            qn_lines.extend(" ".join(f"{x:.12g}" for x in row) for row in rows.tolist())
    hadron_lines.append("#\tsigmaGen\t5.0\tsigmaErr\t0.05")
    qn_lines.append(f"#\tEvent\t{event_id + 1} End ")
    (directory / f"{stem}_final_state_hadrons.dat").write_text("\n".join(hadron_lines) + "\n")
    (directory / f"{stem}_QnVector.dat").write_text("\n".join(qn_lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------
def write_config(  # noqa: C901
    path: Path,
    data_dir: Path,
    k_fractions: dict,
    config_sqrts: int = SQRTS,
    observables: dict | None = None,
    classes=None,
    bins=None,
    table=None,
) -> None:
    """STAT_<config_sqrts>.yaml with only the tested v_n blocks of that pass enabled (2.76 TeV and 200 GeV blocks
    copied in from their configurations), on the test binning, against a data table that holds the truth (so the
    plotter's ratio must be 1). Each block's particles of interest must be the ones the truth assumes.

    observables, classes and bins default to the closure test's; table(name, centrality) gives the data table's
    values per bin (default: the truth)."""
    observables = OBSERVABLES if observables is None else observables
    classes = list(CLASSES) if classes is None else list(classes)
    bins = BINS if bins is None else bins
    if table is None:
        def table(name, centrality):
            return truth(name, centrality, k_fractions=k_fractions[centrality]).tolist()

    sources = {}
    for sqrts in sorted({spec["source"][0] for spec in observables.values()}):
        with (REPO / "config" / f"STAT_{sqrts}.yaml").open() as f:
            sources[sqrts] = yaml.safe_load(f)
    if config_sqrts not in sources:
        with (REPO / "config" / f"STAT_{config_sqrts}.yaml").open() as f:
            sources[config_sqrts] = yaml.safe_load(f)
    config = copy.deepcopy(sources[config_sqrts])
    for value in config.values():
        if isinstance(value, dict):
            for block in value.values():
                if isinstance(block, dict) and ("centrality" in block or "urls" in block):
                    block["enabled"] = False
    config["do_event_outlier_rejection"] = False
    centralities = [list(c) for c in classes]
    for name, spec in observables.items():
        if spec.get("config", SQRTS) != config_sqrts:
            continue
        sqrts, source_name = spec["source"]
        if sqrts != config_sqrts:
            assert source_name not in config["hadron_correlation"], f"{source_name} would replace a {config_sqrts} block"
        block = copy.deepcopy(sources[sqrts]["hadron_correlation"][source_name])
        eta = block["associated_hadron"]["eta"]
        eta = (0.0, float(eta)) if not isinstance(eta, list) else tuple(float(x) for x in eta)
        assert eta == spec["eta"], f"{name}: block eta {eta}, truth assumes {spec['eta']}"
        assert block["associated_hadron"].get("species", "charged") == spec.get("species", "charged"), name
        for key in ("data", "hepdata"):
            block.pop(key, None)
        block.update(enabled=True, centrality=centralities, pt=[bins[0], bins[-1]], bins=bins, custom_data="truth.yaml")
        config["hadron_correlation"][source_name] = block
        table_dir = data_dir / f"STAT/{config_sqrts}/hadron_correlation/{source_name}"
        table_dir.mkdir(parents=True, exist_ok=True)
        centers = [0.5 * (lo + hi) for lo, hi in zip(bins[:-1], bins[1:], strict=True)]
        data = {
            "data_AA": {
                "x": [centers for _ in classes],
                "y": [list(table(name, c)) for c in classes],
                "y_err": [[0.0] * len(centers) for _ in classes],
            }
        }
        (table_dir / "truth.yaml").write_text(yaml.safe_dump(data))
    with path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def generate(work: Path, seed: int, n_per_class: int, events_per_hydro: int, n_outside: int = 4) -> tuple[list[dict], dict]:
    """Two runs with n_reuse_hydro = events_per_hydro, few chunks (the per-chunk setup dominates the test's time).

    Run0001: the hydros of the classes in two tasks (K = 2 and K = 3), each split into two chunks in the middle of a
    hydro. Run0002: one task (K = 3) alternating hydros outside the classes with hydros inside them, in chunks of
    three hydros, so every chunk holds events of a tested class (a chunk without any is the empty-chunk case, which
    the histogrammer of this branch does not handle).

    Returns:
        The runs (stems and chunk sizes) and, per class, the fraction of hydros at each oversampling K.
    """
    rng = np.random.default_rng(seed)
    inputs = work / "inputs"
    skim = work / "skim"
    inputs.mkdir(parents=True)
    skim.mkdir(parents=True)
    hydros = make_hydros(rng, n_per_class, n_outside)
    outside = [h for h in hydros if h["centrality"] is None]
    inside = [h for h in hydros if h["centrality"] is not None]
    mixed = [h for pair in zip(outside, inside[: len(outside)], strict=True) for h in pair]
    rest = inside[len(outside) :]
    half = len(rest) // 2
    n = events_per_hydro
    runs = {
        "Run0001": {
            "tasks": [(rest[:half], 2), (rest[half:], 3)],
            "chunk": (half * n) // 2 + n // 3,
        },
        "Run0002": {"tasks": [(mixed, 3)], "chunk": 3 * n},
    }
    for run, layout in runs.items():
        (skim / f"{run}_info.yaml").write_text(
            yaml.safe_dump(
                {
                    "calculation_type": "jet_energy_loss",
                    "soft_sector_execution_type": "real_time_hydro",
                    "centrality": [0, 50],
                    "set_reuse_hydro": True,
                    "n_reuse_hydro": n,
                    "write_qnvector": True,
                }
            )
        )
        layout["stems"] = []
        for task, (task_hydros, k) in enumerate(layout["tasks"]):
            for hydro in task_hydros:
                hydro["oversampling"] = k
            stem = f"jetscape_PbPb_{run}_{SQRTS}_{task:04d}"
            write_task(rng, inputs, stem, task_hydros, n, k)
            layout["stems"].append(stem)
    k_fractions = {}
    for centrality in CLASSES:
        ks = [h["oversampling"] for h in inside if h["centrality"] == centrality]
        k_fractions[centrality] = {k: ks.count(k) / len(ks) for k in OVERSAMPLING}
    return [{"run": run, "chunk": layout["chunk"], "stems": layout["stems"]} for run, layout in runs.items()], k_fractions


def _merge(output: Path, inputs: list[Path]) -> None:
    hadd = shutil.which("hadd")
    if hadd:
        subprocess.run([hadd, "-f", str(output), *map(str, inputs)], check=True, capture_output=True)
        return
    import ROOT  # noqa: PLC0415

    merger = ROOT.TFileMerger(False)
    merger.OutputFile(str(output), "RECREATE")
    for path in inputs:
        merger.AddFile(str(path))
    assert merger.Merge()


@contextlib.contextmanager
def _cwd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def run_pipeline(work: Path, runs: list[dict], k_fractions: dict, configs=None, **config_options) -> dict:
    """Skim every chunk, then per configuration (default CONFIGS) analyze and histogram every chunk, merge all
    histograms and run the plot stage (config_options go to write_config). Returns {configuration:
    final_results.root}."""
    from jetscape_analysis.analysis import analyze_events_STAT  # noqa: PLC0415
    from jetscape_analysis.analysis.reader import skim_ascii  # noqa: PLC0415
    from plot import histogram_results_STAT, plot_results_STAT  # noqa: PLC0415

    import time  # noqa: PLC0415

    start = time.time()

    def stage(name):
        logger.warning(f"closure stage {name} done at {time.time() - start:.1f} s")

    skim = work / "skim"
    for run in runs:
        for stem in run["stems"]:
            skim_ascii.SkimAscii(
                input_file=work / "inputs" / f"{stem}_final_state_hadrons.dat",
                output_dir=skim / f"{stem}_final_state_hadrons.parquet",
                events_per_chunk=run["chunk"],
            ).skim()
    stage("skim")

    import ROOT  # noqa: PLC0415

    no_pp = work / "no_pp_reference.root"
    ROOT.TFile(str(no_pp), "RECREATE").Close()
    final_results = {}
    for config_sqrts in CONFIGS if configs is None else configs:
        config = work / f"config_{config_sqrts}.yaml"
        write_config(config, work / "data", k_fractions, config_sqrts, **config_options)
        observables, histograms = work / f"observables_{config_sqrts}", work / f"histograms_{config_sqrts}"
        observables.mkdir()
        histograms.mkdir()
        for chunk in sorted(skim.glob("*_final_state_hadrons_*.parquet")):
            analyze_events_STAT.AnalyzeJetscapeEvents_STAT(
                config_file=config, input_file=chunk, output_dir=observables, model_name="jetscape"
            ).analyze_jetscape_events()
        stage(f"analysis ({config_sqrts} configuration)")
        for chunk in sorted(observables.glob("*_observables_*.parquet")):
            histogram_results_STAT.HistogramResults(
                config_file=config, input_file=chunk, output_dir=histograms
            ).histogram_results()
        stage(f"histograms ({config_sqrts} configuration)")
        merged = work / f"jetscape_PbPb_closure_{config_sqrts}_histograms.root"
        _merge(merged, sorted(histograms.glob("*.root")))
        plots = work / f"plots_{config_sqrts}"
        with _cwd(work):  # custom_data tables are read from data/STAT/... relative to the working directory
            plot_results_STAT.PlotResults(
                config_file=config, input_file=merged, output_dir=plots, pp_ref_file=no_pp
            ).plot_results()
        stage(f"plot ({config_sqrts} configuration)")
        final_results[config_sqrts] = plots / "final_results.root"
    return final_results


def read_results(final_results: dict) -> dict:
    """{(observable, centrality): {kind: (values, errors)}} for the model (subtracted, unsubtracted) and the ratio,
    from the final_results.root of each configuration."""
    import uproot  # noqa: PLC0415

    out: dict = {}
    for config_sqrts, path in final_results.items():
        with uproot.open(path) as f:
            keys = {k.split(";", 1)[0] for k in f.keys()}  # noqa: SIM118
            for name, spec in OBSERVABLES.items():
                if spec.get("config", SQRTS) != config_sqrts:
                    continue
                for centrality in CLASSES:
                    out[(name, centrality)] = _read_entry(f, keys, f"hadron_correlation_{spec['source'][1]}_{list(centrality)}")
    return out


def _read_entry(f, keys, label):
    """Model (subtracted, unsubtracted) and model/data ratio of one observable and centrality: (values, errors)."""
    entry = {}
    for kind, key in (
        ("model", f"jetscape_distribution_{label}"),
        ("unsubtracted", f"jetscape_distribution_unsubtracted_{label}"),
        ("ratio", f"ratio_{label}"),
    ):
        if key not in keys:
            continue
        obj = f[key]
        if kind == "ratio":
            values = np.asarray(obj.values(axis="y"))
            errors = 0.5 * (np.asarray(obj.errors("low", axis="y")) + np.asarray(obj.errors("high", axis="y")))
        else:
            values = np.asarray(obj.values())
            errors = np.asarray(obj.errors())
        entry[kind] = (values, errors)
    return entry


def summarize(results: dict, k_fractions: dict) -> dict:
    """Pulls of every observable and bin against the truth (and against the unweighted and unsubtracted truths)."""
    rows = []
    for (name, centrality), entry in results.items():
        values, errors = entry["model"]
        expected = truth(name, centrality, k_fractions=k_fractions[centrality])
        # What the observable would give with charged hadrons at |eta| < 2.5 (wrong slice, or wrong species)
        spec = OBSERVABLES[name]
        wrong = expected * acceptance_factor((0.0, 2.5)) / acceptance_factor(spec["eta"], spec.get("species", "charged"))
        for i, (value, error, t) in enumerate(zip(values, errors, expected, strict=True)):
            rows.append(
                {
                    "observable": name,
                    "centrality": list(centrality),
                    "bin": [BINS[i], BINS[i + 1]],
                    "value": float(value),
                    "error": float(error),
                    "truth": float(t),
                    "pull": float((value - t) / error) if error > 0 else float("nan"),
                    "pull_unweighted": float((value - truth(name, centrality, weighted=False, k_fractions=k_fractions[centrality])[i]) / error),
                    "pull_unsubtracted_truth": float((value - truth(name, centrality, subtracted=False, k_fractions=k_fractions[centrality])[i]) / error),
                    "pull_wrong_acceptance": float((value - wrong[i]) / error),
                }
            )
    return {"rows": rows}


def run_closure(work: Path, seed: int, n_per_class: int, events_per_hydro: int) -> dict:
    import time  # noqa: PLC0415

    start = time.time()
    runs, k_fractions = generate(work, seed, n_per_class, events_per_hydro)
    logger.warning(f"closure generation: {time.time() - start:.1f} s")
    final_results = run_pipeline(work, runs, k_fractions)
    results = read_results(final_results)
    return {"results": results, "summary": summarize(results, k_fractions), "k_fractions": k_fractions, "work": work}


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------
# Sample of the pytest: 2 x 20 hydros (plus 4 outside the classes) x 40 events; 27 observables x 6 bins.
TEST_SEED = 20261211
TEST_HYDROS_PER_CLASS = 20
TEST_EVENTS_PER_HYDRO = 40


@pytest.fixture(scope="module")
def closure(tmp_path_factory):
    pytest.importorskip("fastjet")
    pytest.importorskip("ROOT")
    pytest.importorskip("uproot")
    work = tmp_path_factory.mktemp("vn_closure")
    return run_closure(work, TEST_SEED, TEST_HYDROS_PER_CLASS, TEST_EVENTS_PER_HYDRO)


def test_every_observable_has_a_result(closure):
    for name in OBSERVABLES:
        for centrality in CLASSES:
            entry = closure["results"][(name, centrality)]
            assert "model" in entry, f"{name} {centrality}: no model distribution"
            assert "ratio" in entry, f"{name} {centrality}: no model/data ratio"
            values, errors = entry["model"]
            assert np.all(np.isfinite(values)) and np.all(values != 0), f"{name} {centrality}: empty bins {values}"
            assert np.all(errors > 0), f"{name} {centrality}: errors {errors}"


def test_data_tables_written(closure):
    """Every v_n observable and class gets a Data_*.dat table (the input of the calibration's data), on the
    prediction binning, holding the measured values (here the truth)."""
    data_dir = closure["work"] / "Data"
    # The configurations share one Data directory, and a block name can occur in several of them (v2_ep_atlas at
    # 5.02 and 2.76 TeV): its table holds the observable of the configuration that ran last.
    last = {}
    for config_sqrts in CONFIGS:
        for name, spec in OBSERVABLES.items():
            if spec.get("config", SQRTS) == config_sqrts:
                last[spec["source"][1]] = name
    for name, spec in OBSERVABLES.items():
        if last[spec["source"][1]] != name:
            continue
        for centrality in CLASSES:
            path = data_dir / f"Data_hadron_correlation_{spec['source'][1]}_{list(centrality)}.dat"
            assert path.is_file(), f"{name} {centrality}: no data table {path.name}"
            table = np.loadtxt(path, ndmin=2)
            np.testing.assert_allclose(table[:, 0], BINS[:-1], err_msg=f"{name} {centrality}: x_min")
            np.testing.assert_allclose(table[:, 1], BINS[1:], err_msg=f"{name} {centrality}: x_max")
            expected = truth(name, centrality, k_fractions=closure["k_fractions"][centrality])
            np.testing.assert_allclose(table[:, 2], expected, rtol=1e-6, err_msg=f"{name} {centrality}: values")


def test_ratio_is_model_over_truth(closure):
    """The plotter's final ratio divides the model by the data table, which holds the truth."""
    for (name, centrality), entry in closure["results"].items():
        values, errors = entry["model"]
        ratio, ratio_errors = entry["ratio"]
        expected = truth(name, centrality, k_fractions=closure["k_fractions"][centrality])
        np.testing.assert_allclose(ratio, values / expected, rtol=1e-6, err_msg=f"{name} {centrality}")
        # divide_histogram_by_tgraph drops the model error where the model is negative, so check the error only
        # where it is positive.
        positive = values > 0
        np.testing.assert_allclose(
            ratio_errors[positive], (errors / expected)[positive], rtol=1e-6, err_msg=f"{name} {centrality}"
        )


def test_values_recover_truth(closure):
    """Each observable agrees with the truth: chi2 over its 6 bins (2 centralities x 3 pT bins) within p > 0.001,
    and no bin beyond 4 sigma."""
    by_observable: dict[str, list[float]] = {}
    for row in closure["summary"]["rows"]:
        by_observable.setdefault(row["observable"], []).append(row["pull"])
    for name, pulls in by_observable.items():
        pulls = np.array(pulls)
        assert np.all(np.abs(pulls) < 4), f"{name}: pulls {np.round(pulls, 2)}"
        assert np.sum(pulls**2) < 22.5, f"{name}: chi2 {np.sum(pulls**2):.1f} for {len(pulls)} bins, pulls {np.round(pulls, 2)}"


def test_jackknife_coverage(closure):
    """Pulls of all bins: mean and spread as for unit-normal pulls, and the 1 and 2 sigma coverage.

    The bins are correlated (the same events enter every observable), so the bounds are wide; the multi-seed study
    (``--seeds``) measures the coverage itself.
    """
    pulls = np.array([row["pull"] for row in closure["summary"]["rows"]])
    assert abs(np.mean(pulls)) < 0.6, np.round(pulls, 2)
    assert 0.5 < np.std(pulls) < 1.6, np.round(pulls, 2)
    assert np.mean(np.abs(pulls) < 1) > 0.4, np.round(pulls, 2)
    assert np.mean(np.abs(pulls) < 2) > 0.8, np.round(pulls, 2)


def test_sensitive_to_weights_and_holes(closure):
    """The sample distinguishes the truth from what an analysis without generator weights (+21%), or without hole
    subtraction (-21%), would give: the chi2 against those is larger by more than 30. All bins share the same events,
    so their fluctuations are correlated: over the 32-seed coverage study the margin was 257 and 278 (medians) and
    exceeded 30 in 94% and 97% of the samples; at this test's seed it is 306 and 331."""
    rows = closure["summary"]["rows"]
    chi2 = sum(row["pull"] ** 2 for row in rows)
    chi2_unweighted = sum(row["pull_unweighted"] ** 2 for row in rows)
    chi2_unsubtracted = sum(row["pull_unsubtracted_truth"] ** 2 for row in rows)
    assert chi2_unweighted > chi2 + 30, (chi2, chi2_unweighted)
    assert chi2_unsubtracted > chi2 + 30, (chi2, chi2_unsubtracted)


ACCEPTANCE_OBSERVABLES = ("v2_ep_atlas_eta_0_1", "v2_ep_atlas_eta_1_2", "v2_ep_atlas_eta_2_2p5", "v2_ep_pi0_phenix")
THRESHOLD_WRONG_ACCEPTANCE = 5.0


def test_sensitive_to_acceptance_and_species(closure):
    """The |eta| slices and the PHENIX pi0 are told apart from charged hadrons at |eta| < 2.5 (whose flow differs by
    -12%, +10% and +46% for the slices, +43% for pi0): the chi2 against that is larger by more than 5 over their 24
    bins. A weak test of one sample (the margin was 24 in the median of the 32-seed study, above 5 in 88% of the
    samples; 13 at this test's seed); the coverage study tests these observables against their truths."""
    rows = [row for row in closure["summary"]["rows"] if row["observable"] in ACCEPTANCE_OBSERVABLES]
    chi2 = sum(row["pull"] ** 2 for row in rows)
    chi2_wrong = sum(row["pull_wrong_acceptance"] ** 2 for row in rows)
    assert chi2_wrong > chi2 + THRESHOLD_WRONG_ACCEPTANCE, (chi2, chi2_wrong)


def test_truth_factors():
    """The truth's ingredients: the bin averages of s(pT) and h(pT-hat), the resolution formula's limits and inverse,
    and the acceptance factors."""
    lo, hi = 10.0, 14.0
    pt = np.linspace(lo, hi, 400001)
    np.testing.assert_allclose(spectrum_factor(lo, hi), np.sum(s_of_pt(pt) / pt) / np.sum(1 / pt), rtol=1e-6)
    assert 1.0 < pthat_factor(True) < 1.15
    assert pthat_factor(False) > 1.15 * pthat_factor(True)
    assert resolution(1e-3) == pytest.approx(np.sqrt(np.pi) / 2 * 1e-3, rel=1e-5)
    assert resolution(8.0) == pytest.approx(1.0, abs=5e-3)
    assert inverse_resolution(float(resolution(1.3))) == pytest.approx(1.3, rel=1e-9)
    assert acceptance_factor((0.0, 1.0)) == pytest.approx(1.0)
    assert acceptance_factor((2.0, 2.5)) == pytest.approx(0.6)
    assert acceptance_factor((0.0, 0.35), "pi0") == pytest.approx(PI0_FLOW)
    # |eta| < 2.5: (0.45 * 1 + 0.28 * 0.8 + 0.12 * 0.6) / 0.85
    assert acceptance_factor((0.0, 2.5)) == pytest.approx(0.746 / 0.85)


# ---------------------------------------------------------------------------------------------------------------
# Coverage study: python tests/test_vn_closure.py --seeds 1 2 3 --work <dir>
# ---------------------------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[TEST_SEED])
    parser.add_argument("--hydros-per-class", type=int, default=TEST_HYDROS_PER_CLASS)
    parser.add_argument("--events-per-hydro", type=int, default=TEST_EVENTS_PER_HYDRO)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--keep", action="store_true", help="Keep each seed's working directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.path.insert(0, str(REPO))
    all_rows = []
    for seed in args.seeds:
        work = args.work / f"seed_{seed}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        out = run_closure(work, seed, args.hydros_per_class, args.events_per_hydro)
        rows = out["summary"]["rows"]
        for row in rows:
            row["seed"] = seed
        all_rows += rows
        pulls = np.array([r["pull"] for r in rows])
        print(
            f"seed {seed}: mean pull {pulls.mean():+.3f}, rms {np.sqrt(np.mean(pulls**2)):.3f}, "
            f"|pull|<1 {np.mean(np.abs(pulls) < 1):.2f}, |pull|<2 {np.mean(np.abs(pulls) < 2):.2f}",
            flush=True,
        )
        if not args.keep:
            shutil.rmtree(work)
    (args.work / "pulls.json").write_text(json.dumps(all_rows, indent=1))
    pulls = np.array([r["pull"] for r in all_rows])
    print(
        f"all: {len(pulls)} bins, mean pull {pulls.mean():+.3f}, rms {np.sqrt(np.mean(pulls**2)):.3f}, "
        f"|pull|<1 {np.mean(np.abs(pulls) < 1):.3f}, |pull|<2 {np.mean(np.abs(pulls) < 2):.3f}"
    )
    for name in OBSERVABLES:
        p = np.array([r["pull"] for r in all_rows if r["observable"] == name])
        print(f"  {name:34s} n={len(p):3d} mean {p.mean():+.3f} rms {np.sqrt(np.mean(p**2)):.3f} |p|<1 {np.mean(np.abs(p) < 1):.2f}")


if __name__ == "__main__":
    main()
