"""Known-input closure test of the high-pT v_n chain, from JETSCAPE-format ASCII files to the plotter's output.

Synthetic events with known flow go through the production code path:

    skim_ascii (hadron Parquet + Qn sidecar, parse_qn_vector) -> analyze_events_STAT -> histogram_results_STAT
    -> hadd of all chunks and tasks -> plot_results_STAT (v_n, hydro-jackknife errors, ratio to a data table)

and the plotter's v_n must recover the input flow within its jackknife errors.

The generator
-------------
Each hydro has a centrality, a flow class (soft v_2, v_3 drawn from two values, so v_n fluctuates between hydros),
random planes Psi_2, Psi_3, and an oversampling K (2 or 3) shared by its task. Its soft reference is a JETSCAPE
Qn-vector file: Poisson charged particles in each of the 104 eta cells (one pT cell; 2.5 times denser at |eta| < 1),
with dN/dphi ~ 1 + 2 v_2 cos 2(phi - Psi_2) + 2 v_3 cos 3(phi - Psi_3), summed over K samples per event.

The hard particles of an event come with a pT-hat in [8, 200] GeV, sampled as dN/dln(pT-hat) ~ 1/pT-hat, and a
generator weight w ~ pT-hat^-3 (four orders of magnitude). Their pT follows dN/dpT ~ 1/pT on [9, 32] GeV. A
particle at transverse momentum pT carries

    v_n^hard = kappa_n * s(pT) * h(pT-hat) * v_n^soft(hydro),   with the soft planes,

so the weights change the answer: h rises from 1 to 2 with ln(pT-hat), and the hadron multiplicity too, and the
unweighted mean of h is 21% above the weighted one. Holes (status -1) carry half of that flow in the opposite
direction with 15% of the yield, so hole subtraction changes v_n by +26%. Charged hadrons at 2.5 < |eta| < 3.2 and
neutral hadrons carry the opposite flow: selecting them would bias every observable. Hydros at centrality 4.5% and
40.5% (just outside 5-10% and 30-40% under the analyzer's floor/ceil convention) carry large opposite hard flow:
including them would bias every result.

The truth
---------
With factorized flow and the soft multiplicity independent of the flow class, every estimator converges to

    v_n(pT bin) = kappa_n S_bin H F_obs * (1 - f r) / (1 - f)

with S_bin the spectrum-weighted mean of s(pT) in the bin, H the weight- and yield-weighted mean of h(pT-hat), f = 0.15
and r = -0.5 the hole yield fraction and relative flow, and F_obs the soft factor of each method:

- scalar product (ATLAS, CMS three subevents, ALICE V0A/V0C/TPC): sqrt(<v^2>)
- event plane (unit Q vectors): <v R> / sqrt(<R^2>), R = <cos n(Psi_window - Psi)> of each (class, K), from the
  resolution of a window of Poisson multiplicity
- four-particle cumulant: (2<v^2>^2 - <v^4>)^(1/4)

with averages over the hydro population: the two flow classes equally likely, and K with the realized fraction of
hydros of each centrality class.

Run ``python tests/test_vn_closure.py --seeds 1 2 3 ...`` for a coverage study over independent samples.

.. codeauthor:: Lipei Du
"""

from __future__ import annotations

import argparse
import contextlib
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
# Centrality classes of the test, with the hydro centrality value written to the event headers (the analyzer takes
# [floor, ceil] of it), the soft dN/deta per oversampled event (times MIDRAPIDITY_BOOST at |eta| < 1, the reference of
# the cumulants), and the two soft flow values of each harmonic.
CLASSES = {
    (5, 10): {"center": 7.5, "dndeta": 300.0, "v": {2: (0.04, 0.06), 3: (0.02, 0.03)}},
    (30, 40): {"center": 35.5, "dndeta": 120.0, "v": {2: (0.07, 0.10), 3: (0.025, 0.035)}},
}
MIDRAPIDITY_BOOST = 2.5
# Hydros just outside the classes ([4, 5] and [40, 41]): large opposite hard flow, must never enter a result.
OUTSIDE = (4.5, 40.5)
OUTSIDE_SOFT = {"dndeta": 200.0, "v": {2: (0.09,), 3: (0.04,)}}
OUTSIDE_KAPPA_SIGN = -1.0
OVERSAMPLING = (2, 3)

# Largest hard flow: 2 (|v_2| + |v_3|) = 0.98 (in-class) and 0.93 (outside), so dN/dphi stays positive.
KAPPA = {2: 2.0, 3: 1.3}
PT_RANGE = (9.0, 32.0)  # hard-particle spectrum dN/dpT ~ 1/pT on this range
PTHAT_RANGE = (8.0, 200.0)
# pT-hat sampled as dN/dln(pT-hat) ~ pT-hat^-PTHAT_SAMPLING_POWER, weighted by w ~ pT-hat^-WEIGHT_POWER: the weighted
# distribution falls as pT-hat^-4, the weights span (200/8)^3 ~ 1.6e4, and 40% of the hadrons are effective.
PTHAT_SAMPLING_POWER = 1.0
WEIGHT_POWER = 3.0
WEIGHT_SCALE = 5.0
POI_PER_EVENT = 48.0  # mean charged hadrons per event at the lowest pT-hat (all eta)
NEUTRAL_PER_EVENT = 3.0
# Holes: 15% of the yield, with half the flow in the opposite direction (a larger hole effect for less hole noise)
HOLE_FRACTION = 0.15
HOLE_FLOW = -0.5
# eta of hard particles: |eta| < 1 (45%), 1-2.5 (40%), 2.5-3.2 (15%, opposite flow: outside every POI acceptance)
ETA_REGIONS = ((0.0, 1.0, 0.45), (1.0, 2.5, 0.40), (2.5, 3.2, 0.15))
CHARGED_PIDS = (211, 321, 2212)
NEUTRAL_PIDS = (111, 22, 2112)
MASS = {211: 0.13957, 321: 0.49368, 2212: 0.93827, 111: 0.13498, 22: 0.0, 2112: 0.93957}

# Analysis settings of the test, applied to the shipped blocks
OBSERVABLES = (
    "v2_sp_atlas",
    "v3_sp_atlas",
    "v2_ep_atlas",
    "v3_ep_atlas",
    "v2_sp_cms",
    "v2_sp_alice",
    "v2_four_particle_cumulants_alice",
    "v2_four_particle_cumulants_cms",
)
BINS = [10.0, 14.0, 20.0, 30.0]
QN_GRID = {"pTmin": 0, "pTmax": 6, "NpT": 1, "rapmin": -5.2, "rapmax": 5.2, "Nrap": 104, "Norder": 5}
CELL = 0.1
N_HARMONICS_WRITTEN = QN_GRID["Norder"] - 1
ETA_CENTERS = QN_GRID["rapmin"] + (np.arange(QN_GRID["Nrap"]) + 0.5) * CELL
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


def mean_resolution(v: float, mean_multiplicity: float) -> float:
    """Resolution averaged over a Poisson window multiplicity."""
    m = np.arange(max(0, int(mean_multiplicity - 12 * np.sqrt(mean_multiplicity))), int(mean_multiplicity + 12 * np.sqrt(mean_multiplicity)) + 1)
    log_p = m * np.log(mean_multiplicity) - mean_multiplicity - np.array([np.sum(np.log(np.arange(1, k + 1))) for k in m])
    p = np.exp(log_p)
    return float(np.sum(p * resolution(v * np.sqrt(m))) / np.sum(p))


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


def window_cells(lo: float, hi: float) -> int:
    return round((hi - lo) / CELL)


def soft_factor(observable: str, centrality: tuple[int, int], k_fractions: dict | None = None) -> float:
    """Soft factor F_obs of the truth. k_fractions: fraction of the class's hydros at each oversampling K (the K of a
    task is fixed by the test layout, so the event-plane resolution mix is too); default equal fractions."""
    harmonic = int(observable[1])
    settings = CLASSES[centrality]
    values = np.array(settings["v"][harmonic])
    if "_sp_" in observable:
        return float(np.sqrt(np.mean(values**2)))
    if "four_particle" in observable:
        return float((2 * np.mean(values**2) ** 2 - np.mean(values**4)) ** 0.25)
    if "_ep_atlas" in observable:
        # Opposite FCal half, 3.2 < |eta| < 4.9: 17 cells; mean count K dN/deta per unit eta
        cells = window_cells(3.2, 4.9)  # all at multiplicity 1 (CELL_MULTIPLICITY)
        fractions = k_fractions or {k: 1 / len(OVERSAMPLING) for k in OVERSAMPLING}
        terms = [
            (p / len(values), v, mean_resolution(v, k * settings["dndeta"] * CELL * cells))
            for v in values
            for k, p in fractions.items()
            if p > 0
        ]
        num = sum(p * v * r for p, v, r in terms)
        den = np.sqrt(sum(p * r * r for p, _, r in terms))
        return float(num / den)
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
    harmonic = int(observable[1])
    bins = np.array(BINS)
    pt_part = np.array([spectrum_factor(lo, hi) for lo, hi in zip(bins[:-1], bins[1:], strict=True)])
    return (
        KAPPA[harmonic] * pt_part * pthat_factor(weighted) * soft_factor(observable, centrality, k_fractions) * hole_factor(subtracted)
    )


# ---------------------------------------------------------------------------------------------------------------
# Event generation
# ---------------------------------------------------------------------------------------------------------------
def _sample_phi(rng, v2, v3, psi2, psi3):
    """Azimuths from 1 + 2 v2 cos 2(phi - psi2) + 2 v3 cos 3(phi - psi3), per particle (v2, v3 broadcast)."""
    v2, v3 = np.broadcast_arrays(np.asarray(v2, dtype=np.float64), np.asarray(v3, dtype=np.float64))
    n = v2.size
    phi = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        candidate = rng.uniform(0, 2 * np.pi, todo.size)
        envelope = 1 + 2 * (np.abs(v2[todo]) + np.abs(v3[todo]))
        assert np.all(envelope < 3), "flow too large: dN/dphi must stay positive"
        density = 1 + 2 * v2[todo] * np.cos(2 * (candidate - psi2)) + 2 * v3[todo] * np.cos(3 * (candidate - psi3))
        accept = rng.uniform(0, envelope) < density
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
                    "v": {n: settings["v"][n][k] for n in (2, 3)},
                    "kappa_sign": 1.0,
                }
            )
    for i in range(n_outside):
        hydros.append(
            {
                "centrality": None,
                "center": OUTSIDE[i % len(OUTSIDE)],
                "dndeta": OUTSIDE_SOFT["dndeta"],
                "v": {n: OUTSIDE_SOFT["v"][n][0] for n in (2, 3)},
                "kappa_sign": OUTSIDE_KAPPA_SIGN,
            }
        )
    order = rng.permutation(len(hydros))
    hydros = [hydros[i] for i in order]
    for hydro in hydros:
        hydro["psi"] = {n: rng.uniform(0, 2 * np.pi / n) for n in (2, 3)}
    return hydros


_PHI_GRID = np.linspace(0.0, 2 * np.pi, 8193)


def _sample_phi_common(rng, n, v2, v3, psi2, psi3):
    """n azimuths with common flow, by inverting the tabulated cumulative distribution (piecewise linear on 8192
    intervals: the sampled v_n are exact to ~1e-7)."""
    g = _PHI_GRID
    cdf = g + v2 * (np.sin(2 * (g - psi2)) + np.sin(2 * psi2)) + 2 * v3 / 3 * (np.sin(3 * (g - psi3)) + np.sin(3 * psi3))
    return np.interp(rng.uniform(0.0, 2 * np.pi, n), cdf, g)


def _soft_event(rng, hydro, oversampling):
    """Per-cell count and sum of cos(n phi), sin(n phi) (n = 1..N_HARMONICS_WRITTEN) of one event's soft sample."""
    n_cells = QN_GRID["Nrap"]
    counts = rng.poisson(oversampling * hydro["dndeta"] * CELL * CELL_MULTIPLICITY)
    phi = _sample_phi_common(rng, int(counts.sum()), hydro["v"][2], hydro["v"][3], hydro["psi"][2], hydro["psi"][3])
    cell = np.repeat(np.arange(n_cells), counts)
    z = np.exp(1j * phi)
    powers = [z]
    for _ in range(N_HARMONICS_WRITTEN - 1):
        powers.append(powers[-1] * z)
    q_cos = np.array([np.bincount(cell, p.real, n_cells) for p in powers])
    q_sin = np.array([np.bincount(cell, p.imag, n_cells) for p in powers])
    return counts, q_cos, q_sin


def _hard_particles(rng, hydro, pthat, mean_count, flow_scale):
    """Hard particles of one class (shower or holes): pT, eta, phi, pid."""
    n = rng.poisson(mean_count * u_of_pthat(pthat))
    pt = np.exp(rng.uniform(np.log(PT_RANGE[0]), np.log(PT_RANGE[1]), n))
    region = rng.choice(len(ETA_REGIONS), n, p=[r[2] for r in ETA_REGIONS])
    lo = np.array([r[0] for r in ETA_REGIONS])[region]
    hi = np.array([r[1] for r in ETA_REGIONS])[region]
    eta = rng.uniform(lo, hi) * rng.choice((-1.0, 1.0), n)
    # Particles outside every POI acceptance carry the opposite flow
    sign = np.where(region == len(ETA_REGIONS) - 1, -1.0, 1.0) * hydro["kappa_sign"]
    scale = flow_scale * sign * s_of_pt(pt) * h_of_pthat(pthat)
    phi = _sample_phi(rng, KAPPA[2] * scale * hydro["v"][2], KAPPA[3] * scale * hydro["v"][3], hydro["psi"][2], hydro["psi"][3])
    pid = rng.choice(CHARGED_PIDS, n) * rng.choice((-1, 1), n)
    return pt, eta, phi, pid


def _neutral_particles(rng, hydro, pthat):
    n = rng.poisson(NEUTRAL_PER_EVENT)
    pt = np.exp(rng.uniform(np.log(PT_RANGE[0]), np.log(PT_RANGE[1]), n))
    eta = rng.uniform(-2.5, 2.5, n)
    scale = -hydro["kappa_sign"] * s_of_pt(pt) * h_of_pthat(pthat)
    phi = _sample_phi(rng, KAPPA[2] * scale * hydro["v"][2], KAPPA[3] * scale * hydro["v"][3], hydro["psi"][2], hydro["psi"][3])
    pid = rng.choice(NEUTRAL_PIDS, n)
    return pt, eta, phi, pid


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
            shower = _hard_particles(rng, hydro, pthat, POI_PER_EVENT, 1.0)
            neutral = _neutral_particles(rng, hydro, pthat)
            holes = _hard_particles(rng, hydro, pthat, HOLE_FRACTION * POI_PER_EVENT, HOLE_FLOW)
            lines = _particle_lines(0, *shower, status=0)
            lines += _particle_lines(len(lines), *neutral, status=0)
            lines += _particle_lines(len(lines), *holes, status=-1)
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
def write_config(path: Path, data_dir: Path, k_fractions: dict) -> None:
    """STAT_5020.yaml with only the tested v_n blocks enabled, on the test binning, against a data table that holds
    the truth (so the plotter's ratio must be 1)."""
    with (REPO / "config" / f"STAT_{SQRTS}.yaml").open() as f:
        config = yaml.safe_load(f)
    for value in config.values():
        if isinstance(value, dict):
            for block in value.values():
                if isinstance(block, dict) and ("centrality" in block or "urls" in block):
                    block["enabled"] = False
    config["do_event_outlier_rejection"] = False
    centralities = [list(c) for c in CLASSES]
    for name in OBSERVABLES:
        block = config["hadron_correlation"][name]
        for key in ("data", "hepdata"):
            block.pop(key, None)
        block.update(enabled=True, centrality=centralities, pt=[BINS[0], BINS[-1]], bins=BINS, custom_data="truth.yaml")
        table = data_dir / f"STAT/{SQRTS}/hadron_correlation/{name}"
        table.mkdir(parents=True, exist_ok=True)
        centers = [0.5 * (lo + hi) for lo, hi in zip(BINS[:-1], BINS[1:], strict=True)]
        data = {
            "data_AA": {
                "x": [centers for _ in CLASSES],
                "y": [truth(name, c, k_fractions=k_fractions[c]).tolist() for c in CLASSES],
                "y_err": [[0.0] * len(centers) for _ in CLASSES],
            }
        }
        (table / "truth.yaml").write_text(yaml.safe_dump(data))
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


def run_pipeline(work: Path, runs: list[dict], k_fractions: dict) -> Path:
    """Skim, analyze and histogram every chunk, merge all histograms, run the plot stage. Returns final_results.root."""
    from jetscape_analysis.analysis import analyze_events_STAT  # noqa: PLC0415
    from jetscape_analysis.analysis.reader import skim_ascii  # noqa: PLC0415
    from plot import histogram_results_STAT, plot_results_STAT  # noqa: PLC0415

    import time  # noqa: PLC0415

    start = time.time()

    def stage(name):
        logger.warning(f"closure stage {name} done at {time.time() - start:.1f} s")

    config = work / "config.yaml"
    write_config(config, work / "data", k_fractions)
    skim, observables, histograms = work / "skim", work / "observables", work / "histograms"
    observables.mkdir()
    histograms.mkdir()
    for run in runs:
        for stem in run["stems"]:
            skim_ascii.SkimAscii(
                input_file=work / "inputs" / f"{stem}_final_state_hadrons.dat",
                output_dir=skim / f"{stem}_final_state_hadrons.parquet",
                events_per_chunk=run["chunk"],
            ).skim()
    stage("skim")
    for chunk in sorted(skim.glob("*_final_state_hadrons_*.parquet")):
        analyze_events_STAT.AnalyzeJetscapeEvents_STAT(
            config_file=config, input_file=chunk, output_dir=observables, model_name="jetscape"
        ).analyze_jetscape_events()
    stage("analysis")
    for chunk in sorted(observables.glob("*_observables_*.parquet")):
        histogram_results_STAT.HistogramResults(
            config_file=config, input_file=chunk, output_dir=histograms
        ).histogram_results()
    stage("histograms")
    merged = work / f"jetscape_PbPb_closure_{SQRTS}_histograms.root"
    _merge(merged, sorted(histograms.glob("*.root")))

    import ROOT  # noqa: PLC0415

    no_pp = work / "no_pp_reference.root"
    ROOT.TFile(str(no_pp), "RECREATE").Close()
    plots = work / "plots"
    with _cwd(work):  # custom_data tables are read from data/STAT/... relative to the working directory
        plot_results_STAT.PlotResults(
            config_file=config, input_file=merged, output_dir=plots, pp_ref_file=no_pp
        ).plot_results()
    stage("plot")
    return plots / "final_results.root"


def read_results(final_results: Path) -> dict:
    """{(observable, centrality): {kind: (values, errors)}} for the model (subtracted, unsubtracted) and the ratio."""
    import uproot  # noqa: PLC0415

    out: dict = {}
    with uproot.open(final_results) as f:
        keys = {k.split(";", 1)[0] for k in f.keys()}  # noqa: SIM118
        for name in OBSERVABLES:
            for centrality in CLASSES:
                label = f"hadron_correlation_{name}_{list(centrality)}"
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
                out[(name, centrality)] = entry
    return out


def summarize(results: dict, k_fractions: dict) -> dict:
    """Pulls of every observable and bin against the truth (and against the unweighted and unsubtracted truths)."""
    rows = []
    for (name, centrality), entry in results.items():
        values, errors = entry["model"]
        expected = truth(name, centrality, k_fractions=k_fractions[centrality])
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
    return {"results": results, "summary": summarize(results, k_fractions), "k_fractions": k_fractions}


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------
# Sample of the pytest: 2 x 20 hydros (plus 4 outside the classes) x 40 events.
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
    """Pulls of all 48 bins: mean and spread as for unit-normal pulls, and the 1 and 2 sigma coverage.

    The bins are correlated (the same events enter every observable), so the bounds are wide; the multi-seed study
    (``--seeds``) measures the coverage itself.
    """
    pulls = np.array([row["pull"] for row in closure["summary"]["rows"]])
    assert abs(np.mean(pulls)) < 0.6, np.round(pulls, 2)
    assert 0.5 < np.std(pulls) < 1.6, np.round(pulls, 2)
    assert np.mean(np.abs(pulls) < 1) > 0.4, np.round(pulls, 2)
    assert np.mean(np.abs(pulls) < 2) > 0.8, np.round(pulls, 2)


def test_sensitive_to_weights_and_holes(closure):
    """The sample distinguishes the truth from what an analysis without generator weights, or without hole
    subtraction, would give: the chi2 against those is much larger."""
    rows = closure["summary"]["rows"]
    chi2 = sum(row["pull"] ** 2 for row in rows)
    chi2_unweighted = sum(row["pull_unweighted"] ** 2 for row in rows)
    chi2_unsubtracted = sum(row["pull_unsubtracted_truth"] ** 2 for row in rows)
    assert chi2_unweighted > 2 * chi2 + 40, (chi2, chi2_unweighted)
    assert chi2_unsubtracted > 2 * chi2 + 40, (chi2, chi2_unsubtracted)


def test_unsubtracted_result(closure):
    """The unsubtracted result recovers the truth without hole subtraction, where the plotter writes it."""
    for (name, centrality), entry in closure["results"].items():
        if "unsubtracted" not in entry:
            continue
        values, errors = entry["unsubtracted"]
        expected = truth(name, centrality, subtracted=False, k_fractions=closure["k_fractions"][centrality])
        pulls = (values - expected) / errors
        assert np.all(np.abs(pulls) < 4), f"{name} {centrality}: {np.round(pulls, 2)}"


def test_truth_factors():
    """The truth's ingredients: the bin averages of s(pT) and h(pT-hat), and the resolution formula's limits."""
    lo, hi = 10.0, 14.0
    pt = np.linspace(lo, hi, 400001)
    np.testing.assert_allclose(spectrum_factor(lo, hi), np.sum(s_of_pt(pt) / pt) / np.sum(1 / pt), rtol=1e-6)
    assert 1.0 < pthat_factor(True) < 1.15
    assert pthat_factor(False) > 1.15 * pthat_factor(True)
    assert resolution(1e-3) == pytest.approx(np.sqrt(np.pi) / 2 * 1e-3, rel=1e-5)
    assert resolution(8.0) == pytest.approx(1.0, abs=5e-3)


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
