"""The pT cut of every enabled v_n block falls on an edge of its histogram bins, or outside them.

A cut inside a bin leaves that bin holding only the hadrons on one side of the cut, while the plot stage still compares
it with the data point of the whole bin (e.g. STAR v2{2}: a 4.5 GeV cut in the 3.65-4.55 GeV bin). Needs the HEPData
submodule; run from the repository root."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

ROOT_DIR = Path(__file__).parent.parent
try:  # the real ROOT where installed, so tests run after this one in the same session do not get the mock
    import ROOT  # noqa: F401
except ImportError:
    sys.modules.setdefault("ROOT", mock.MagicMock())
sys.path.insert(0, str(ROOT_DIR / "plot"))
plot_utils = pytest.importorskip("plot_results_STAT_utils")

SQRTS = (200, 2760, 5020)


def _vn_blocks():
    for sqrts in SQRTS:
        with open(ROOT_DIR / "config" / f"STAT_{sqrts}.yaml") as f:
            config = yaml.safe_load(f)
        for name, block in config.get("hadron_correlation", {}).items():
            if isinstance(block, dict) and block.get("enabled", True) and plot_utils.is_flow_observable(name):
                for index, centrality in enumerate(block["centrality"]):
                    yield sqrts, name, block, index, centrality


@pytest.mark.skipif(
    not any((ROOT_DIR / "data" / "hard-sector-data-curation").iterdir()), reason="HEPData submodule not initialised"
)
@pytest.mark.parametrize(("sqrts", "name", "block", "index", "centrality"), list(_vn_blocks()), ids=lambda v: str(v))
def test_pt_cut_on_bin_edge(monkeypatch, sqrts, name, block, index, centrality):
    monkeypatch.chdir(ROOT_DIR)
    bins = plot_utils.PlotUtils().bins_from_config(
        block, sqrts, "hadron_correlation", name, centrality, index, is_AA=True
    )
    assert len(bins) > 1, (sqrts, name, centrality)
    for cut in block["pt"][:2]:
        inside = bins[0] < cut < bins[-1]
        assert not inside or np.any(np.isclose(bins, cut)), (sqrts, name, centrality, cut, list(bins))
