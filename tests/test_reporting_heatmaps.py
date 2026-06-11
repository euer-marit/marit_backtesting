"""Regression tests for monthly/quarterly heatmap labeling and coverage.

Guards two bugs fixed in reporting.py:
1. Heatmap columns were relabeled positionally (['Jan','Feb',...][:n]), which
   mislabeled months/quarters whenever a partial year was missing some of them.
2. Returns were computed from month-end equity pct_change(), which dropped the
   first (partial) month/quarter as NaN. They are now compounded from daily net
   returns, so the opening partial period is included.
"""

import sys

sys.path.insert(0, "src")

import numpy as np
import pandas as pd
import pytest

from marit_backtesting import VectorBacktester
from marit_backtesting.reporting import (
    generate_report,
    plot_monthly_heatmap,
    plot_quarterly_heatmap,
)

pytest.importorskip("plotly")


@pytest.fixture
def partial_year_bt():
    """A backtest starting mid-year (Aug) so some months/quarters are absent."""
    dates = pd.bdate_range("2025-08-01", "2026-06-10")
    tickers = ["A", "B"]
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0.0004, 0.01, (len(dates), 2)), index=dates, columns=tickers)
    weights = pd.DataFrame(0.5, index=dates, columns=tickers)
    bt = VectorBacktester(returns, weights)
    bt.calculate_equity()
    return bt


def _heatmap_labels(fig):
    return list(fig.data[0].x)


def test_monthly_heatmap_labels_match_actual_months(partial_year_bt):
    labels = _heatmap_labels(plot_monthly_heatmap(partial_year_bt, show=False))
    # The opening month (Aug) must be present and no spurious month appears.
    assert "Aug" in labels
    assert "Jul" not in labels  # July is outside the range; must not be invented
    valid = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    assert all(lbl in valid for lbl in labels)


def test_quarterly_heatmap_includes_opening_quarter(partial_year_bt):
    labels = _heatmap_labels(plot_quarterly_heatmap(partial_year_bt, show=False))
    assert "Q3" in labels  # Aug-Sep opening partial quarter
    assert all(lbl in ["Q1", "Q2", "Q3", "Q4"] for lbl in labels)


def test_monthly_values_compound_daily_returns(partial_year_bt):
    """First-month return equals compounded daily net returns for that month."""
    bt = partial_year_bt
    expected_aug = ((1 + bt.net_returns).resample("ME").prod() - 1).iloc[0] * 100
    fig = plot_monthly_heatmap(bt, show=False)
    aug_idx = list(fig.data[0].x).index("Aug")
    aug_value = fig.data[0].z[0][aug_idx]  # first (and only) year row
    assert aug_value == pytest.approx(expected_aug, rel=1e-9)


def test_generate_report_heatmaps_labeled_correctly(partial_year_bt, tmp_path):
    fig = generate_report(partial_year_bt, output_path=str(tmp_path / "r.html"), show=False)
    heatmaps = [t for t in fig.data if t.type == "heatmap"]
    month_labels = [list(t.x) for t in heatmaps if any(str(x).startswith(("Jan", "Aug")) for x in t.x)]
    assert any("Aug" in labels for labels in month_labels)
