from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from pantryload.data import Dataset, Panel, load_dataset
from pantryload.decompose import Decomposition, decompose_fit
from pantryload.events import derive_events
from pantryload.model import FitResult, fit_panel
from pantryload.roi import analyse
from pantryload.simulate import Simulation, simulate, write_simulation


@dataclass
class Analysis:
    dataset: Dataset
    events: pd.DataFrame
    fit: FitResult
    decomp: Decomposition
    table: pd.DataFrame


def run_analysis(dataset: Dataset, seasonality: bool = True) -> Analysis:
    events = derive_events(dataset.panel)
    fit = fit_panel(dataset.panel, seasonality=seasonality)
    decomp = decompose_fit(fit, events)
    table = analyse(dataset.panel, events, decomp, dataset.fees)
    return Analysis(dataset, events, fit, decomp, table)


@pytest.fixture(scope="session")
def sim() -> Simulation:
    return simulate(13)


@pytest.fixture(scope="session")
def data_dir(sim, tmp_path_factory):
    return write_simulation(sim, tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="session")
def dataset(data_dir) -> Dataset:
    return load_dataset(data_dir)


@pytest.fixture(scope="session")
def analysis(dataset) -> Analysis:
    return run_analysis(dataset)


@pytest.fixture(scope="session")
def analysis_no_season(dataset) -> Analysis:
    return run_analysis(dataset, seasonality=False)


def tiny_skus() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sku": ["A-1", "A-2", "B-1"],
            "flavour": ["A", "A", "B"],
            "size": ["single", "family", "single"],
            "retail_price": [10.0, 20.0, 10.0],
            "list_price": [7.0, 14.0, 7.0],
            "unit_cost": [3.0, 8.0, 3.0],
        }
    ).set_index("sku")


def tiny_panel(weeks: int = 30, units: float = 100.0) -> Panel:
    """Retailer R1 with two same-flavour siblings (A-1, A-2) and one other flavour (B-1)."""
    series = [("R1", "A-1"), ("R1", "A-2"), ("R1", "B-1")]
    shape = (3, weeks)
    return Panel(
        series=series,
        skus=tiny_skus(),
        units=np.full(shape, units),
        depth=np.zeros(shape),
        feature=np.zeros(shape),
        display=np.zeros(shape),
    )
