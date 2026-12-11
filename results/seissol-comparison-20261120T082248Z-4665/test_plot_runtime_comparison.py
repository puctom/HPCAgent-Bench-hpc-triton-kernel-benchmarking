# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from hpcagent_bench.stats.figures.runtime_comparison import IMPLEMENTATIONS, figure


def data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mode": mode,
                "preset": preset,
                "implementation": impl,
                "median_ms": 10.0 + i,
                "q25_ms": 9.0 + i,
                "q75_ms": 11.0 + i,
            }
            for mode in ("dense", "pattern")
            for preset in ("S", "M", "L")
            for i, impl in enumerate(IMPLEMENTATIONS)
        ]
    )


def test_runtime_plot_preserves_milliseconds_and_uses_two_log_panels() -> None:
    fig = figure(data(), "Test caption")
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert ax.get_yscale() == "log"
        assert sorted(p.get_height() for p in ax.patches) == [10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13]
    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].get_texts()] == list(IMPLEMENTATIONS)
    plt.close(fig)


def test_runtime_plot_rejects_missing_measurements() -> None:
    with pytest.raises(ValueError, match="one measured row"):
        figure(data().iloc[:-1], "Incomplete")


@pytest.mark.parametrize("baseline", IMPLEMENTATIONS[:2])
def test_speedup_plot_divides_baseline_by_runtime(baseline: str) -> None:
    fig = figure(data(), "Test caption", baseline=baseline)
    reference = 10 + IMPLEMENTATIONS.index(baseline)
    expected = sorted([reference / (10 + i) for i in range(4)] * 3)
    for ax in fig.axes:
        assert sorted(p.get_height() for p in ax.patches) == pytest.approx(expected)
        assert ax.get_yscale() == "log"
    plt.close(fig)
