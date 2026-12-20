"""Reproducibility checks for the experimental profile declared in the paper."""
from __future__ import annotations

from typing import Any, Mapping

from evaluation.metrics import benign_class_index


PAPER_CLIENT_COUNTS = {5, 10, 20}


def _get(mapping: Mapping[str, Any], path: str, default: Any = None) -> Any:
    value: Any = mapping
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def paper_alignment_issues(
    cfg: Mapping[str, Any], dataset_summary: Mapping[str, Any]
) -> list[str]:
    """Return every deviation from Section 6.1 of the supplied manuscript."""
    dataset_name = _get(cfg, "dataset.name")
    if dataset_name not in {"datasense", "edge_iiotset", "ciciot2025"}:
        return ["the synthetic dataset is a smoke-test fixture, not a paper benchmark"]

    expected = {
        "federation.participation": 1.0,
        "federation.rounds": 40,
        "federation.local_epochs": 2,
        "federation.batch_size": 64,
        "federation.lr": 0.05,
        "federation.ref_fraction": 0.05,
        "federation.test_fraction": 0.20,
        "model.name": "residual_mlp",
        "model.width": 256,
        "model.n_blocks": 3,
        "model.dropout": 0.1,
        "blocks.scheme": "layer_group",
        "blocks.n_groups": 4,
        "router.alpha": 0.5,
        "router.tau": 0.15,
        "router.kappa": 12.0,
        "router.eta": 1.0,
        "router.gamma_u": 50.0,
        "router.gamma_s": 10.0,
        "router.epsilon": 1.0e-8,
        "router.T_R": 5,
        "router.delta": 0.05,
        "router.lambda_s": 0.1,
        "unlearning.forget_client": 0,
    }
    issues = []
    for path, wanted in expected.items():
        actual = _get(cfg, path)
        if actual != wanted:
            issues.append(f"{path}={actual!r}; paper profile requires {wanted!r}")

    client_count = int(_get(cfg, "federation.n_clients", 0))
    if client_count not in PAPER_CLIENT_COUNTS:
        issues.append(
            f"federation.n_clients={client_count}; paper evaluates only 5, 10, or 20"
        )

    # Section 6.1.2: SGD with Nesterov momentum 0.9 and a class-weighted
    # cross-entropy loss.
    paper_optimizer = {
        "federation.momentum": 0.9,
        "federation.nesterov": True,
        "federation.class_balanced_loss": True,
    }
    for path, wanted in paper_optimizer.items():
        actual = _get(cfg, path)
        if actual != wanted:
            issues.append(f"{path}={actual!r}; paper profile requires {wanted!r}")
    non_paper_optimizer = {
        "federation.weight_decay": (0.0, 0, None),
        "federation.label_smoothing": (0.0, 0, None),
        "federation.grad_clip_norm": (0.0, 0, None),
    }
    for path, allowed in non_paper_optimizer.items():
        actual = _get(cfg, path)
        if actual not in allowed:
            issues.append(f"{path}={actual!r} is not part of the paper optimizer")
    # Section 6.1.2: the reported model is chosen by deletion-aware early
    # stopping within the 40-round budget.
    if not bool(_get(cfg, "federation.early_stopping.enabled", False)):
        issues.append("early stopping is disabled; the paper selects the "
                      "checkpoint by deletion-aware early stopping")
    if not bool(_get(cfg, "federation.early_stopping.deletion_aware.enabled", False)):
        issues.append("deletion-aware checkpoint selection is disabled; the "
                      "paper requires it")

    profile = _get(cfg, f"dataset.{dataset_name}", {})
    if profile.get("max_rows") is not None:
        issues.append("dataset.max_rows is set; this is a subset/smoke run")
    if bool(profile.get("categorical_hashing", {}).get("enabled", False)):
        issues.append("categorical hashing is enabled; the paper drops nonnumeric fields")
    if not bool(dataset_summary.get("all_configured_rows_used")):
        issues.append("not all configured rows were used")
    if not bool(dataset_summary.get("matches_expected_class_set")):
        issues.append("observed classes do not match the paper benchmark")
    class_names = dataset_summary.get("class_names")
    if class_names and benign_class_index(class_names) is None:
        issues.append(
            "observed classes include no benign/normal class; binary attack "
            "precision, recall, and FPR are undefined"
        )
    return issues


def paper_alignment_summary(
    cfg: Mapping[str, Any], dataset_summary: Mapping[str, Any]
) -> dict[str, Any]:
    issues = paper_alignment_issues(cfg, dataset_summary)
    return {
        "matches_declared_paper_profile": not issues,
        "deviations": issues,
    }
