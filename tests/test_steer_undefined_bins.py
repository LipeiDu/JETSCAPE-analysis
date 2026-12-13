"""Prediction tables drop the bins that final_results.h5 marks undefined (NaN) at any design point."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("h5py")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parent.parent / "plot"))
steer = pytest.importorskip("steer_aggregate_and_plot_observables")


def _tables():
    values = pd.DataFrame({"design_point0": [np.nan, 0.10, 0.12, 0.05], "design_point1": [np.nan, 0.11, np.nan, 0.06]})
    errors = pd.DataFrame({"design_point0": [np.nan, 0.01, 0.02, 0.01], "design_point1": [np.nan, 0.01, np.nan, 0.01]})
    data = np.array([[4, 5, 0.2, 0.01], [5, 6, 0.15, 0.01], [6, 8, 0.12, 0.01], [8, 10, 0.1, 0.01]])
    return values, errors, data


def test_values_errors_and_data_lose_the_same_bins():
    values, errors, data = _tables()
    out_values, out_data, n = steer.drop_undefined_bins(values, values, data)
    out_errors, _, _ = steer.drop_undefined_bins(errors, values, data)
    assert n == 2  # bin 0 undefined everywhere, bin 2 at design point 1 only
    assert list(out_values.index) == [1, 3]
    assert list(out_errors.index) == [1, 3]
    np.testing.assert_array_equal(out_data[:, 0], [5, 8])
    assert not out_values.isna().any().any()
    assert not out_errors.isna().any().any()


def test_subset_of_rows_keeps_alignment():
    """After the data-coverage selection the prediction holds only some bins; the mask follows its index."""
    values, _, data = _tables()
    subset = values.iloc[[1, 2], :]
    out, out_data, n = steer.drop_undefined_bins(subset, values, data[[1, 2], :])
    assert n == 1
    assert list(out.index) == [1]
    np.testing.assert_array_equal(out_data[:, 0], [5])


def test_defined_tables_unchanged():
    values = pd.DataFrame({"design_point0": [0.0, 0.1], "design_point1": [0.0, 0.2]})
    data = np.zeros((2, 4))
    out, out_data, n = steer.drop_undefined_bins(values, values, data)
    assert n == 0
    assert out is values
    assert out_data is data
