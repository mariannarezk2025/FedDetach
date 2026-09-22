"""CIC-IIoT-2025 (Kaggle ``cleaned_final.csv``) dataset adapter."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from data.datasense import load_configured_csv_dataset


def load_ciciot2025(cfg: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load every row of the Kaggle CIC-IIoT-2025 ``cleaned_final.csv``.

    The profile matches only that file, so other CSVs extracted next to it are
    never concatenated, and ``max_rows: null`` keeps the complete file.
    """
    return load_configured_csv_dataset(
        cfg,
        "ciciot2025",
        source_name="CIC-IIoT-2025 (Kaggle cleaned_final.csv)",
        source_url="https://www.kaggle.com/datasets/muhammadirfan4/cic-iiot-2025",
    )
