"""Model/data ratio errors (PlotUtils.divide_histogram_by_tgraph) for positive and negative values."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT")
sys.path.insert(0, str(Path(__file__).parent.parent / "plot"))
plot_utils = pytest.importorskip("plot_results_STAT_utils")


def _ratio(h_values, h_errors, g_values, g_errors, include_tgraph_uncertainties=True):
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    h = ROOT.TH1D("h_ratio_test", "", 3, edges)
    for i, (v, e) in enumerate(zip(h_values, h_errors, strict=True), start=1):
        h.SetBinContent(i, v)
        h.SetBinError(i, e)
    g = ROOT.TGraphAsymmErrors(3)
    for i, (v, e) in enumerate(zip(g_values, g_errors, strict=True)):
        g.SetPoint(i, 0.5 + i, v)
        g.SetPointError(i, 0, 0, e, e)
    r = plot_utils.PlotUtils().divide_histogram_by_tgraph(h, g, include_tgraph_uncertainties)
    values = np.array([r.GetPointY(i) for i in range(r.GetN())])
    low = np.array([r.GetErrorYlow(i) for i in range(r.GetN())])
    high = np.array([r.GetErrorYhigh(i) for i in range(r.GetN())])
    return values, low, high


def test_errors_combine_in_quadrature_for_any_sign():
    h, eh = [0.10, -0.05, 0.08], [0.02, 0.03, 0.04]
    g, eg = [0.20, 0.10, -0.04], [0.01, 0.02, 0.01]
    values, low, high = _ratio(h, eh, g, eg)
    ratio = np.divide(h, g)
    expected = np.abs(ratio) * np.hypot(np.divide(eg, g), np.divide(eh, h))
    np.testing.assert_allclose(values, ratio)
    np.testing.assert_allclose(low, expected)
    np.testing.assert_allclose(high, expected)
    assert np.all(low > 0)


def test_model_error_only():
    h, eh = [0.10, -0.05, 0.08], [0.02, 0.03, 0.04]
    g, eg = [0.20, 0.10, -0.04], [0.01, 0.02, 0.01]
    _, low, high = _ratio(h, eh, g, eg, include_tgraph_uncertainties=False)
    np.testing.assert_allclose(low, np.abs(np.divide(eh, g)))
    np.testing.assert_allclose(high, low)
