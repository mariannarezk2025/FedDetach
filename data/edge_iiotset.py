"""Edge-IIoTset dataset adapter."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from data.datasense import load_configured_csv_dataset


def load_edge_iiotset(cfg: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the selected DNN Edge-IIoTset CSV.

    The profile deliberately matches only ``DNN-EdgeIIoT-dataset.csv``. The
    extracted archive also contains per-attack CSVs and a smaller ML subset;
    concatenating those files would duplicate and mix datasets.
    """
    return load_configured_csv_dataset(
        cfg,
        "edge_iiotset",
        source_name="Edge-IIoTset",
        source_url=(
            "https://www.kaggle.com/datasets/mohamedamineferrag/"
            "edgeiiotset-cyber-security-dataset-of-iot-iiot"
        ),
    )
