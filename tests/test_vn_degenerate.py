"""Degenerate inputs through the whole high-pT v_n chain: skim, analysis, histograms, merge, plot stage.

Small samples (peripheral classes, 200 GeV, v4) make the estimators undefined: a negative subevent correlation
<Re(Q_A Q_B*)>, a c{4} or <<2>> of the wrong sign, a class or a pT bin without particles, few hydro jackknife groups.
This test builds such a sample with the closure test's generator (tests/test_vn_closure.py) and checks what reaches
final_results.root and final_results.h5 (the input of the calibration tables). Only the hole-subtracted v_n is
written there: the plotter computes the unsubtracted one but does not keep it for hadron observables.

- (5, 10)   normal: as in the closure test (20 hydros); must still recover its truth.
- (30, 40)  twisted: the soft planes at eta < 0 are rotated by pi/2, so the v2 correlation of a backward with a
            forward window is negative (cos 2(pi/2) = -1) while the v4 one is unchanged (cos 4(pi/2) = 1). The
            ATLAS and PHENIX two-window v2 are then undefined in every bin; v4 stays defined. 8 hydros.
- (40, 50)  flowless: no soft (hence no hard) flow; every reference fluctuates about zero, sign at random.
            3 hydros, so most of the 20 jackknife groups are empty.
- (60, 70)  empty: no events at all. The plot stage skips such a class (no cross-section histogram): it gets no
            result rather than an empty one.
- pT bin 40-60 GeV: no particles (the hard spectrum ends at 32 GeV).

One estimator of each kind in the 5.02 TeV configuration: two-window SP and EP, the full-window event plane on a
union of windows (PHENIX), three subevents with opposite and average pairing, v2{2} and v2{4}.

Needs ROOT and fastjet (the analysis image); skipped otherwise. About a minute.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_vn_closure as closure_test

logger = logging.getLogger(__name__)

NORMAL, TWISTED, FLOWLESS, EMPTY = (5, 10), (30, 40), (40, 50), (60, 70)
CLASSES = (NORMAL, TWISTED, FLOWLESS, EMPTY)
BINS = [10.0, 14.0, 20.0, 30.0, 40.0, 60.0]
EMPTY_BIN = 4  # 40-60 GeV
N_TRUTH_BINS = 3  # the closure test's bins
OBSERVABLES = (
    "v2_sp_atlas",
    "v4_sp_atlas",
    "v2_ep_atlas",
    "v2_ep_pi0_phenix",
    "v2_sp_cms",
    "v2_ep_alice",
    "v2_two_particle_cumulants_cms",
    "v2_four_particle_cumulants_cms",
)
# Undefined in every bin by construction: negative two-window v2 correlation
TWISTED_UNDEFINED = ("v2_sp_atlas", "v2_ep_atlas", "v2_ep_pi0_phenix")
HYDROS = {NORMAL: 20, TWISTED: 8, FLOWLESS: 3}
EVENTS_PER_HYDRO = 40
SEED = 20261212


def _hydros(rng) -> list[dict]:
    normal = closure_test.CLASSES[NORMAL]
    settings = {
        NORMAL: {"center": normal["center"], "dndeta": normal["dndeta"], "v": normal["v"], "twist": 0.0},
        TWISTED: {"center": 35.5, "dndeta": 120.0, "v": {2: (0.10,), 3: (0.06,), 4: (0.05,)}, "twist": np.pi / 2},
        FLOWLESS: {"center": 45.5, "dndeta": 80.0, "v": {2: (0.0,), 3: (0.0,), 4: (0.0,)}, "twist": 0.0},
    }
    hydros = []
    for centrality, count in HYDROS.items():
        s = settings[centrality]
        for _ in range(count):
            k = int(rng.integers(len(s["v"][2])))
            hydros.append(
                {
                    "centrality": centrality,
                    "center": s["center"],
                    "dndeta": s["dndeta"],
                    "v": {n: s["v"][n][k] for n in closure_test.HARMONICS},
                    "kappa_sign": 1.0,
                    "twist": s["twist"],
                    "psi": {n: rng.uniform(0, 2 * np.pi / n) for n in closure_test.HARMONICS},
                }
            )
    return [hydros[i] for i in rng.permutation(len(hydros))]


def generate(work: Path) -> tuple[list[dict], dict]:
    """One run, two tasks (K = 2 and 3), each in two chunks; every chunk holds events of several classes."""
    import yaml  # noqa: PLC0415

    rng = np.random.default_rng(SEED)
    inputs, skim = work / "inputs", work / "skim"
    inputs.mkdir(parents=True)
    skim.mkdir(parents=True)
    hydros = _hydros(rng)
    half = len(hydros) // 2
    n = EVENTS_PER_HYDRO
    run = "Run0001"
    (skim / f"{run}_info.yaml").write_text(
        yaml.safe_dump(
            {
                "calculation_type": "jet_energy_loss",
                "soft_sector_execution_type": "real_time_hydro",
                "centrality": [0, 100],
                "set_reuse_hydro": True,
                "n_reuse_hydro": n,
                "write_qnvector": True,
            }
        )
    )
    stems = []
    for task, (task_hydros, k) in enumerate(((hydros[:half], 2), (hydros[half:], 3))):
        for hydro in task_hydros:
            hydro["oversampling"] = k
        stem = f"jetscape_PbPb_{run}_{closure_test.SQRTS}_{task:04d}"
        closure_test.write_task(rng, inputs, stem, task_hydros, n, k)
        stems.append(stem)
    ks = [h["oversampling"] for h in hydros if h["centrality"] == NORMAL]
    k_fractions = {NORMAL: {k: ks.count(k) / len(ks) for k in closure_test.OVERSAMPLING}}
    return [{"run": run, "chunk": (half * n) // 2 + n // 3, "stems": stems}], k_fractions


def _table(_name, _centrality):
    """Data table: a flat 0.1 (only the normal class is compared with its truth, read from the model itself)."""
    return [0.1] * (len(BINS) - 1)


@pytest.fixture(scope="module")
def degenerate(tmp_path_factory):
    pytest.importorskip("fastjet")
    pytest.importorskip("ROOT")
    uproot = pytest.importorskip("uproot")
    h5py = pytest.importorskip("h5py")

    work = tmp_path_factory.mktemp("vn_degenerate")
    runs, k_fractions = generate(work)
    observables = {name: closure_test.OBSERVABLES[name] for name in OBSERVABLES}
    final_results = closure_test.run_pipeline(
        work,
        runs,
        k_fractions,
        configs=[closure_test.SQRTS],
        observables=observables,
        classes=CLASSES,
        bins=BINS,
        table=_table,
    )[closure_test.SQRTS]

    model, ratio = {}, {}
    with uproot.open(final_results) as f:
        keys = {k.split(";", 1)[0] for k in f.keys()}  # noqa: SIM118
        for name in OBSERVABLES:
            for centrality in CLASSES:
                label = f"hadron_correlation_{name}_{list(centrality)}"
                key = f"jetscape_distribution_{label}"
                if key in keys:
                    model[(name, centrality)] = (np.asarray(f[key].values()), np.asarray(f[key].errors()))
                if f"ratio_{label}" in keys:
                    ratio[(name, centrality)] = np.asarray(f[f"ratio_{label}"].values(axis="y"))
    with h5py.File(final_results.with_suffix(".h5"), "r") as hf:
        h5 = {key: np.asarray(hf[key]) for key in hf}
    return {"model": model, "ratio": ratio, "h5": h5, "k_fractions": k_fractions}


def _undefined(values, errors):
    """How the plot stage writes an undefined bin: left empty (0, error 0)."""
    return (values == 0) & (errors == 0)


def test_every_result_written(degenerate):
    """Every observable gets a model distribution in every class that has events, degenerate or not (the plot stage
    did not stop), and none in the class without events."""
    for name in OBSERVABLES:
        for centrality in CLASSES:
            written = (name, centrality) in degenerate["model"]
            assert written == (centrality != EMPTY), f"{name} {centrality}: written {written}"


def test_no_nan_or_inf(degenerate):
    """No NaN or infinity reaches final_results.root; final_results.h5 has NaN exactly in the undefined v_n bins."""
    for key, (values, errors) in degenerate["model"].items():
        assert np.all(np.isfinite(values)), (key, values, errors)
        assert np.all(np.isfinite(errors)), (key, values, errors)
        label = f"jetscape_distribution_hadron_correlation_{key[0]}_{list(key[1])}"
        for suffix in ("_values", "_errors"):
            h5 = degenerate["h5"][label + suffix]
            np.testing.assert_array_equal(np.isnan(h5), _undefined(values, errors), err_msg=label + suffix)
    for key, values in degenerate["h5"].items():
        assert not np.any(np.isinf(values)), (key, values)


def test_bins_defined_or_empty(degenerate):
    """Each bin is either defined (a positive error) or empty: never a value with error 0."""
    for key, (values, errors) in degenerate["model"].items():
        ok = (errors > 0) | _undefined(values, errors)
        assert np.all(ok), (key, values, errors)


def test_known_undefined_bins_are_empty(degenerate):
    """The empty pT bin and the twisted class's two-window v2 are undefined, not a number."""
    for (name, centrality), (values, errors) in degenerate["model"].items():
        undefined = _undefined(values, errors)
        if centrality == TWISTED and name in TWISTED_UNDEFINED:
            assert np.all(undefined), (name, centrality, values, errors)
        else:
            assert undefined[EMPTY_BIN], (name, centrality, values, errors)


def test_defined_where_expected(degenerate):
    """The normal class is defined in the closure test's bins; so is the twisted class's v4 (its v4 correlation is
    unchanged by the twist)."""
    for name in OBSERVABLES:
        values, errors = degenerate["model"][(name, NORMAL)]
        assert np.all(errors[:N_TRUTH_BINS] > 0), (name, values, errors)
    values, errors = degenerate["model"][("v4_sp_atlas", TWISTED)]
    assert np.all(errors[:N_TRUTH_BINS] > 0), (values, errors)


def test_normal_class_unaffected(degenerate):
    """The normal class still recovers its truth beside the degenerate classes: chi2 over its 3 bins below 16 per
    observable (the closure test's 8 observables of this sample), every |pull| below 4."""
    for name in OBSERVABLES:
        values, errors = degenerate["model"][(name, NORMAL)]
        expected = closure_test.truth(name, NORMAL, k_fractions=degenerate["k_fractions"][NORMAL])
        pulls = (values[:N_TRUTH_BINS] - expected) / errors[:N_TRUTH_BINS]
        assert np.sum(pulls**2) < 16, (name, np.round(pulls, 2))
        assert np.all(np.abs(pulls) < 4), (name, np.round(pulls, 2))


def test_ratio_finite(degenerate):
    """The model/data ratio of every observable and class is finite (empty model bins give 0)."""
    for key, values in degenerate["ratio"].items():
        assert np.all(np.isfinite(values)), (key, values)


def test_undefined_bins_distinguishable_in_h5(degenerate):
    """An undefined bin reaches the calibration input as NaN, not as v_n = 0 +- 0."""
    for name in TWISTED_UNDEFINED:
        key = f"jetscape_distribution_hadron_correlation_{name}_{list(TWISTED)}"
        values, errors = degenerate["h5"][f"{key}_values"], degenerate["h5"][f"{key}_errors"]
        assert np.all(np.isnan(values)), (name, values)
        assert np.all(np.isnan(errors)), (name, errors)
