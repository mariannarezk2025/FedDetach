"""CSV loading and preprocessing for DataSense CIC-IIoT-2025.

The dataset path is supplied at runtime. It may point either to one CSV file
or to an extracted dataset directory. Preprocessing options live in YAML so
the exact transformation used by a run is saved with its checkpoints.
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher


TOKEN_RE = re.compile(r"[A-Za-z0-9_.:-]+")
TARGET_LIKE_RE = re.compile(r"label|target|attack|categor|class", re.IGNORECASE)


def _hashed_categorical_features(
    frame: pd.DataFrame, columns: List[str], n_features: int
) -> np.ndarray:
    """Encode selected string fields with deterministic feature hashing."""

    def rows():
        for values in frame[columns].itertuples(index=False, name=None):
            tokens = []
            for column, value in zip(columns, values):
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    continue
                tokens.extend(
                    f"{column}={token}" for token in TOKEN_RE.findall(str(value))
                )
            yield tokens or ["__empty_categorical_row__"]

    hasher = FeatureHasher(
        n_features=n_features, input_type="string", alternate_sign=True
    )
    return hasher.transform(rows()).toarray().astype(np.float32)


def discover_csv_files(
    path_value: str | os.PathLike[str] | None,
    patterns: str | Sequence[str] = "*.csv",
    *,
    allow_multiple: bool = True,
) -> List[Path]:
    """Resolve a direct CSV path or discover CSVs below a directory."""
    if path_value is None or not str(path_value).strip():
        raise ValueError(
            "No dataset path was configured. Pass --data-path PATH, set "
            "FEDDETACH_DATA_PATH, or set dataset.<name>.path in YAML."
        )

    expanded = os.path.expandvars(str(path_value).strip())
    source = Path(expanded).expanduser()
    if source.is_file():
        if source.suffix.lower() != ".csv":
            raise ValueError(f"Dataset file must be CSV, received: {source}")
        return [source.resolve()]
    if not source.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {source}")
    if not source.is_dir():
        raise ValueError(f"Dataset path is neither a CSV nor a directory: {source}")

    requested = [patterns] if isinstance(patterns, str) else list(patterns)
    if not requested:
        raise ValueError("At least one CSV discovery pattern is required")
    files = sorted(
        {
            candidate.resolve()
            for pattern in requested
            for candidate in source.glob(pattern)
            if candidate.is_file() and candidate.suffix.lower() == ".csv"
        },
        key=lambda path: str(path).lower(),
    )
    if not files:
        joined = ", ".join(repr(pattern) for pattern in requested)
        raise FileNotFoundError(
            f"No CSV files matched {joined} below dataset directory '{source}'."
        )
    if not allow_multiple and len(files) != 1:
        matches = "\n  - ".join(str(path) for path in files)
        raise RuntimeError(
            "Expected exactly one paper dataset CSV, but found "
            f"{len(files)} matches:\n  - {matches}"
        )
    return files


def _find_label_column(df: pd.DataFrame, cfg: dict) -> str:
    explicit = cfg.get("label_column")
    if explicit:
        if explicit not in df.columns:
            raise KeyError(
                f"Configured label_column '{explicit}' is not present. "
                f"Available columns: {list(df.columns)[:20]}..."
            )
        return explicit

    casefolded = {str(column).casefold(): str(column) for column in df.columns}
    for candidate in cfg.get("label_candidates", []):
        match = casefolded.get(str(candidate).casefold())
        if match is not None:
            return match
    raise KeyError(
        "Could not detect the target column. Set label_column in the selected "
        f"dataset profile. Available columns: {list(df.columns)[:20]}..."
    )


def _read_csvs(files: Sequence[Path], cfg: dict) -> pd.DataFrame:
    frames = []
    expected_columns = None
    excluded = (
        set(cfg.get("drop_columns", []))
        | set(cfg.get("alternate_label_columns", []))
    )
    hashing_cfg = cfg.get("categorical_hashing", {})
    hash_columns = set(hashing_cfg.get("columns") or [])
    label_names = set(cfg.get("label_candidates", []))
    if cfg.get("label_column"):
        label_names.add(cfg["label_column"])
    for path in files:
        header = pd.read_csv(path, nrows=0)
        raw_columns = list(header.columns)
        stripped_columns = [str(column).strip() for column in raw_columns]
        if len(set(stripped_columns)) != len(stripped_columns):
            raise ValueError(f"Duplicate column names after trimming in: {path}")
        rename = dict(zip(raw_columns, stripped_columns))
        keep = [
            raw
            for raw, stripped in zip(raw_columns, stripped_columns)
            if stripped not in excluded
            or stripped in label_names
            or stripped in hash_columns
        ]
        frame = pd.read_csv(path, usecols=keep, low_memory=False).rename(columns=rename)
        columns = tuple(frame.columns)
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise ValueError(
                "All concatenated CSV files must have the same ordered schema. "
                f"Schema mismatch in: {path}"
            )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _validate_expected_classes(labels: pd.Series, cfg: dict) -> None:
    expected = cfg.get("expected_classes")
    if not expected:
        return
    expected_set = {str(value).strip() for value in expected}
    actual_set = set(labels.unique().tolist())
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    if not missing and not unexpected:
        return
    details = []
    if missing:
        details.append(f"missing={missing}")
    if unexpected:
        details.append(f"unexpected={unexpected}")
    message = "Target classes do not match the paper dataset: " + ", ".join(details)
    validation = str(cfg.get("class_validation", "error")).lower()
    if validation == "warn" or cfg.get("max_rows"):
        warnings.warn(message)
    elif validation != "ignore":
        raise ValueError(message)


def load_configured_csv_dataset(
    cfg: dict,
    profile_name: str,
    *,
    source_name: str,
    source_url: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load one configured tabular dataset using the paper preprocessing."""
    dcfg = cfg["dataset"][profile_name]
    files = discover_csv_files(
        dcfg.get("path"),
        dcfg.get("csv_glob", "*.csv"),
        allow_multiple=bool(dcfg.get("allow_multiple_files", True)),
    )
    print(f"Loading {source_name} from {len(files)} CSV file(s)")
    for path in files:
        print(f"  {path}")

    df = _read_csvs(files, dcfg)
    input_rows = len(df)
    if dcfg.get("drop_duplicates", False):
        df = df.drop_duplicates(ignore_index=True)
        print(f"Removed {input_rows - len(df):,} duplicate rows")

    label_col = _find_label_column(df, dcfg)
    valid_labels = df[label_col].notna() & df[label_col].astype(str).str.strip().ne("")
    if not valid_labels.all():
        dropped = int((~valid_labels).sum())
        warnings.warn(f"Dropping {dropped} rows with a missing target label")
        df = df.loc[valid_labels].reset_index(drop=True)

    max_rows = dcfg.get("max_rows")
    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("dataset.<name>.max_rows must be positive or null")
        if len(df) > max_rows:
            df = df.sample(
                n=max_rows, random_state=int(cfg.get("seed", 0))
            ).reset_index(drop=True)

    labels = df[label_col].astype(str).str.strip()
    category_map = dcfg.get("category_map")
    if category_map:
        labels = labels.map(lambda value: category_map.get(value, value))
    _validate_expected_classes(labels, dcfg)

    alternate_targets = set(dcfg.get("alternate_label_columns", []))
    target_names = {
        str(name).casefold()
        for name in (*dcfg.get("label_candidates", []), *alternate_targets, label_col)
    }
    drop = set(dcfg.get("drop_columns", []))
    feat_df = df.drop(columns=[
        column for column in df.columns
        if column in drop or str(column).casefold() in target_names
    ])

    non_numeric = feat_df.select_dtypes(exclude=[np.number]).columns.tolist()
    hashed_features = None
    hashing_cfg = dcfg.get("categorical_hashing", {})
    if non_numeric and hashing_cfg.get("enabled", False):
        configured = hashing_cfg.get("columns")
        hash_columns = (
            [column for column in configured if column in non_numeric]
            if configured
            else non_numeric
        )
        if hash_columns:
            n_hash = int(hashing_cfg.get("n_features", 96))
            hashed_features = _hashed_categorical_features(df, hash_columns, n_hash)
            warnings.warn(
                f"Hashed non-numeric columns into {n_hash} features: {hash_columns}"
            )
        feat_df = feat_df.drop(columns=non_numeric)
    elif non_numeric:
        # This is the paper-aligned behavior for both real benchmarks.
        print(f"Dropping {len(non_numeric)} non-numeric feature column(s)")
        feat_df = feat_df.drop(columns=non_numeric)

    if feat_df.shape[1] == 0 and hashed_features is None:
        raise ValueError(
            f"No numeric features remain after preprocessing {source_name}. "
            f"Check the selected CSV. Source: {source_url}"
        )

    print(f"Target column: {label_col}")
    print(
        f"Numeric feature columns ({feat_df.shape[1]}): "
        f"{', '.join(map(str, feat_df.columns))}"
    )
    target_like = [c for c in feat_df.columns if TARGET_LIKE_RE.search(str(c))]
    if target_like:
        warnings.warn(
            f"Feature columns with target-like names were kept: {target_like}. "
            "If they encode the class, add them to alternate_label_columns."
        )

    X = feat_df.to_numpy(dtype=np.float64)
    if hashed_features is not None:
        X = np.concatenate([X, hashed_features.astype(np.float64)], axis=1)
    X[~np.isfinite(X)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        column_means = np.nanmean(X, axis=0)
    column_means = np.where(np.isfinite(column_means), column_means, 0.0)
    nan_rows, nan_columns = np.where(np.isnan(X))
    X[nan_rows, nan_columns] = column_means[nan_columns]

    means, standard_deviations = X.mean(axis=0), X.std(axis=0)
    standard_deviations[standard_deviations < 1e-12] = 1.0
    X = ((X - means) / standard_deviations).astype(np.float32)

    class_names = sorted(labels.unique().tolist())
    name_to_index = {name: index for index, name in enumerate(class_names)}
    y = labels.map(name_to_index).to_numpy(dtype=np.int64)
    print(
        f"Prepared {len(y):,} rows, {X.shape[1]} features, "
        f"{len(class_names)} classes"
    )
    return X, y, class_names


def load_datasense(cfg: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the DataSense CIC-IIoT-2025 profile."""
    return load_configured_csv_dataset(
        cfg,
        "datasense",
        source_name="DataSense CIC-IIoT-2025",
        source_url="https://www.unb.ca/cic/datasets/iiot-dataset-2025.html",
    )
