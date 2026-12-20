"""Unit tests for the core routing and unlearning components.

Each test targets one architecture component and its defining equation.
Run with:  pytest tests/ -q
"""
import copy
import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import pandas as pd
import yaml

from data.ciciot2025 import load_ciciot2025
from data.datasense import (
    _hashed_categorical_features,
    discover_csv_files,
    load_datasense,
)
from data.edge_iiotset import load_edge_iiotset
from data.partition import dirichlet_partition
from evaluation.metrics import benign_class_index, classification_report
from experiments.aggregate_runs import (
    METRICS,
    REPO_ROOT,
    aggregate,
    load_runs,
    normalized_config,
    portable_run_dir,
    summarize_values,
)
from experiments.paper_profile import paper_alignment_summary
from federated.aggregation import router_shared_update
from federated.block_partition import BlockPartitioner
from federated.server import deletion_candidate_better
from federated.server import FederatedServer
from models.mlp import MLP, ResidualMLP
from router.agreement import agreement_score, leave_one_out_mean
from router.knowledge_router import LOCSOptimizationContext
from router.locs import (
    RepresentationProbe,
    differentiable_locs_loss,
    loo_distance,
    stability_score,
)
from router.redundancy import redundancy_score, remaining_client_basis
from router.routing_score import (
    audit_due,
    final_mask,
    final_sharedness,
    initial_mask,
    initial_sharedness,
    provisional_score,
    split_block,
)
from router.usefulness import (
    exact_usefulness,
    first_order_usefulness,
    normalize_usefulness,
    reference_gradient,
)
from unlearning.erasable_memory import ErasableMemory
from unlearning.structural_detachment import effective_model, preview_detach, structural_detach
from unlearning.verification import js_distance, js_divergence

torch.manual_seed(0)


def test_dataset_discovery_accepts_file_and_recursive_directory(tmp_path):
    nested = tmp_path / "archive" / "selected"
    nested.mkdir(parents=True)
    csv_path = nested / "DNN-EdgeIIoT-dataset.csv"
    csv_path.write_text("feature,Attack_type\n1,Normal\n", encoding="utf-8")
    assert discover_csv_files(csv_path) == [csv_path.resolve()]
    assert discover_csv_files(
        tmp_path, "**/DNN-EdgeIIoT-dataset.csv", allow_multiple=False
    ) == [csv_path.resolve()]


def test_datasense_profile_drops_alternate_targets_and_string_metadata(tmp_path):
    classes = [
        "benign", "bruteforce", "ddos", "dos",
        "malware", "mitm", "recon", "web",
    ]
    frame = pd.DataFrame({
        "feature_a": np.arange(len(classes), dtype=float),
        "feature_b": [1.0, 2.0, np.inf, 4.0, 5.0, 6.0, 7.0, 8.0],
        "device_name": ["sensor"] * len(classes),
        "network_ips_all": ["['10.0.0.1']"] * len(classes),
        "label1": ["benign" if name == "benign" else "attack" for name in classes],
        "label2": classes,
    })
    csv_path = tmp_path / "datasense.csv"
    frame.to_csv(csv_path, index=False)
    cfg = {
        "seed": 7,
        "dataset": {
            "name": "datasense",
            "datasense": {
                "path": str(csv_path),
                "label_column": "label2",
                "alternate_label_columns": ["label1"],
                "drop_columns": ["device_name", "network_ips_all"],
                "expected_classes": classes,
                "class_validation": "error",
                "max_rows": None,
                "categorical_hashing": {"enabled": False},
            },
        },
    }
    X, y, names = load_datasense(cfg)
    assert X.shape == (len(classes), 2)
    assert len(y) == len(classes)
    assert set(names) == set(classes)
    assert np.isfinite(X).all()
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-6)


def test_edge_profile_uses_attack_type_without_binary_label_leakage(tmp_path):
    classes = [
        "Normal", "Backdoor", "DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP",
        "DDoS_UDP", "Fingerprinting", "MITM", "Password", "Port_Scanning",
        "Ransomware", "SQL_injection", "Uploading", "Vulnerability_scanner",
        "XSS",
    ]
    frame = pd.DataFrame({
        "numeric_a": np.arange(len(classes), dtype=float),
        "numeric_b": np.arange(len(classes), dtype=float) ** 2,
        "frame.time": ["timestamp"] * len(classes),
        "http.request.method": ["GET"] * len(classes),
        "Attack_label": [0] + [1] * (len(classes) - 1),
        "Attack_type": classes,
    })
    csv_path = tmp_path / "DNN-EdgeIIoT-dataset.csv"
    frame.to_csv(csv_path, index=False)
    cfg = {
        "seed": 7,
        "dataset": {
            "name": "edge_iiotset",
            "edge_iiotset": {
                "path": str(tmp_path),
                "csv_glob": "**/DNN-EdgeIIoT-dataset.csv",
                "allow_multiple_files": False,
                "label_column": "Attack_type",
                "alternate_label_columns": ["Attack_label"],
                "drop_columns": ["frame.time", "http.request.method"],
                "expected_classes": classes,
                "class_validation": "error",
                "drop_duplicates": False,
                "max_rows": None,
                "categorical_hashing": {"enabled": False},
            },
        },
    }
    X, y, names = load_edge_iiotset(cfg)
    assert X.shape == (len(classes), 2)
    assert len(y) == len(classes)
    assert set(names) == set(classes)


CICIOT_CLASSES = ["bruteforce", "ddos", "dos", "malware", "mitm", "recon", "web"]


def _ciciot_frame(rows_per_class: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    labels = [name for name in CICIOT_CLASSES for _ in range(rows_per_class)]
    n = len(labels)
    return pd.DataFrame({
        "device_name": ["sensor"] * n,
        "label_full": [f"attack_{name}_variant" for name in labels],
        "label1": ["attack"] * n,
        "label2": labels,
        "timestamp": ["2025-01-01"] * n,
        "network_ips_all": ["['10.0.0.1']"] * n,
        "packet_size_avg": rng.normal(size=n),
        "ttl_avg": rng.normal(size=n),
        "flow_count": rng.integers(0, 50, size=n),
    })


def _ciciot_cfg(data_path) -> dict:
    with open("configs/ciciot2025.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["dataset"]["ciciot2025"]["path"] = str(data_path)
    return cfg


def test_ciciot2025_profile_reads_only_cleaned_final_and_keeps_every_row(tmp_path):
    nested = tmp_path / "archive" / "selected"
    nested.mkdir(parents=True)
    frame = _ciciot_frame(rows_per_class=40)
    frame.to_csv(nested / "cleaned_final.csv", index=False)
    frame.head(3).to_csv(nested / "combined_dataset_100k.csv", index=False)

    cfg = _ciciot_cfg(tmp_path)
    assert cfg["dataset"]["ciciot2025"]["max_rows"] is None
    X, y, names = load_ciciot2025(cfg)
    assert X.shape == (len(frame), 3)
    assert len(y) == len(frame)
    assert names == sorted(CICIOT_CLASSES)
    assert benign_class_index(names) is None


def test_ciciot2025_profile_rejects_an_unexpected_class_set(tmp_path):
    frame = _ciciot_frame(rows_per_class=5)
    frame.loc[0, "label2"] = "benign"
    frame.to_csv(tmp_path / "cleaned_final.csv", index=False)
    with pytest.raises(ValueError, match="unexpected=.*benign"):
        load_ciciot2025(_ciciot_cfg(tmp_path))


def test_ciciot2025_profile_excludes_label_named_columns_and_warns_on_target_like_features(tmp_path):
    frame = _ciciot_frame(rows_per_class=5)
    frame["Label"] = frame["label2"].map({name: i for i, name in enumerate(CICIOT_CLASSES)})
    frame["attack_code"] = frame["Label"]
    frame.to_csv(tmp_path / "cleaned_final.csv", index=False)
    with pytest.warns(UserWarning, match="attack_code"):
        X, _, _ = load_ciciot2025(_ciciot_cfg(tmp_path))
    assert X.shape[1] == 4


class _IdentityLogits(nn.Module):
    def forward(self, inputs):
        return inputs


def test_normal_is_the_benign_class_for_edge_metrics():
    logits = torch.tensor([
        [10.0, 0.0, 0.0],  # Normal sample incorrectly predicted as Backdoor.
        [10.0, 0.0, 0.0],  # Backdoor correctly detected as an attack.
        [0.0, 0.0, 10.0],  # XSS correctly detected as an attack.
    ])
    labels = torch.tensor([1, 0, 2])
    report = classification_report(
        _IdentityLogits(), {}, logits, labels, ["Backdoor", "Normal", "XSS"]
    )
    assert report["false_positive_rate"] == pytest.approx(1.0)
    assert report["attack_recall"] == pytest.approx(1.0)
    assert report["attack_precision"] == pytest.approx(2.0 / 3.0)


def test_benign_class_index_recognizes_aliases_and_absence():
    assert benign_class_index(["Backdoor", " NORMAL ", "XSS"]) == 1
    assert benign_class_index(["benign", "dos"]) == 0
    assert benign_class_index(CICIOT_CLASSES) is None


def test_attack_only_labels_leave_binary_metrics_undefined():
    report = classification_report(
        _IdentityLogits(), {}, torch.eye(3), torch.tensor([0, 1, 2]),
        ["dos", "mitm", "web"],
    )
    assert report["attack_precision"] is None
    assert report["attack_recall"] is None
    assert report["false_positive_rate"] is None


def test_paper_profile_marks_row_caps_as_non_reproduction():
    with open("configs/datasense.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    full_summary = {
        "all_configured_rows_used": True,
        "matches_expected_class_set": True,
    }
    assert paper_alignment_summary(cfg, full_summary)[
        "matches_declared_paper_profile"
    ]

    capped_summary = {
        "all_configured_rows_used": False,
        "matches_expected_class_set": True,
    }
    cfg["dataset"]["datasense"]["max_rows"] = 1000
    alignment = paper_alignment_summary(cfg, capped_summary)
    assert not alignment["matches_declared_paper_profile"]
    assert any("max_rows" in issue for issue in alignment["deviations"])


def test_ciciot2025_config_follows_paper_training_profile_and_flags_missing_benign():
    with open("configs/ciciot2025.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    summary = {
        "all_configured_rows_used": True,
        "matches_expected_class_set": True,
        "class_names": ["benign", *CICIOT_CLASSES],
    }
    assert paper_alignment_summary(cfg, summary)["matches_declared_paper_profile"]

    summary["class_names"] = CICIOT_CLASSES
    alignment = paper_alignment_summary(cfg, summary)
    assert not alignment["matches_declared_paper_profile"]
    assert [issue for issue in alignment["deviations"] if "benign" not in issue] == []


def test_hashed_categorical_features_are_deterministic():
    frame = pd.DataFrame({
        "protocols": ["['tcp', 'mqtt']", "['udp']", "[]"],
        "ports": ["['80', '1883']", "['53']", "[]"],
    })
    a = _hashed_categorical_features(frame, ["protocols", "ports"], 16)
    b = _hashed_categorical_features(frame, ["protocols", "ports"], 16)
    assert a.shape == (3, 16)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()


def test_aggregate_statistics_use_sample_standard_deviation():
    stats = summarize_values([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean"] == pytest.approx(3.0)
    assert stats["std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0


def test_aggregate_config_normalization_only_ignores_repeat_fields():
    base = {
        "seed": 42,
        "training_seed": 42,
        "output_dir": "results",
        "model": {"name": "residual_mlp", "width": 256},
        "federation": {
            "lr": 0.05,
            "resolved_class_weights": [1.0, 2.0],
            "partition": {"scheme": "dirichlet", "seed": 42},
        },
    }
    repeat = copy.deepcopy(base)
    repeat["seed"] = repeat["training_seed"] = 7
    repeat["federation"]["partition"]["seed"] = 7
    repeat["federation"]["resolved_class_weights"] = [0.5, 3.0]
    assert normalized_config(base) == normalized_config(repeat)
    repeat["federation"]["lr"] = 0.01
    assert normalized_config(base) != normalized_config(repeat)


def test_aggregate_run_dirs_are_repo_relative_and_portable():
    absolute = os.path.join(REPO_ROOT, "results", "seed7")
    assert portable_run_dir(absolute) == "results/seed7"


def _write_fake_run(directory, seed, class_names, attack_value):
    results = {"best_deletion_safe": True, "class_names": class_names}
    for spec in METRICS:
        *parents, leaf = spec.path.split(".")
        node = results
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = attack_value if spec.needs_benign else 1.0
    directory.mkdir()
    (directory / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (directory / "config.yaml").write_text(
        yaml.safe_dump({"seed": seed, "training_seed": seed}), encoding="utf-8"
    )


def test_aggregate_skips_attack_metrics_only_when_the_run_has_no_benign_class(tmp_path):
    for seed in (1, 2):
        _write_fake_run(tmp_path / f"attack_only{seed}", seed, CICIOT_CLASSES, None)
    rows = load_runs([str(tmp_path / "attack_only1"), str(tmp_path / "attack_only2")])
    reported = {item["metric"] for item in aggregate(rows)}
    assert "after_accuracy" in reported
    assert not reported & {"attack_precision", "attack_recall", "fpr"}

    _write_fake_run(tmp_path / "with_benign", 3, ["benign", *CICIOT_CLASSES], None)
    with pytest.raises(ValueError, match="precision_attack"):
        load_runs([str(tmp_path / "with_benign")])


def test_residual_mlp_is_partition_and_router_compatible():
    model = ResidualMLP(20, 8, width=32, n_blocks=2, dropout=0.1)
    part = BlockPartitioner(model, "layer_group", 4)
    state = {n: torch.randn_like(v) for n, v in model.state_dict().items()}
    reconstructed = part.merge(part.split(state))
    for name in state:
        assert torch.allclose(state[name], reconstructed[name], atol=1e-7)


# ---------------------------------------------------------------- Agreement
def test_agreement_identical_directions_is_one():
    v = torch.randn(50)
    blocks = {0: v, 1: 2.0 * v, 2: 0.5 * v}
    w = {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
    loo = leave_one_out_mean(blocks, w, exclude=0)   # Eq. 4
    a = agreement_score(blocks[0], loo)              # Eq. 5–6
    assert a == pytest.approx(1.0, abs=1e-4)


def test_agreement_opposite_directions_is_zero():
    v = torch.randn(50)
    blocks = {0: v, 1: -v, 2: -v}
    w = {0: 0.5, 1: 0.25, 2: 0.25}
    loo = leave_one_out_mean(blocks, w, exclude=0)
    a = agreement_score(blocks[0], loo)
    assert a == pytest.approx(0.0, abs=1e-4)


def test_agreement_range():
    for _ in range(20):
        blocks = {i: torch.randn(30) for i in range(4)}
        w = {i: 0.25 for i in range(4)}
        loo = leave_one_out_mean(blocks, w, exclude=1)
        assert 0.0 <= agreement_score(blocks[1], loo) <= 1.0


# ---------------------------------------------------------------- Usefulness
def _tiny_model_and_data():
    m = MLP(6, 3, hidden=[8])
    X = torch.randn(40, 6)
    y = torch.randint(0, 3, (40,))
    theta = {n: v.clone() for n, v in m.state_dict().items()}
    return m, theta, X, y


def test_first_order_matches_exact_for_small_steps():
    """Eq. 10b — the first-order estimate must match Eq. 9 as η Δ → 0."""
    m, theta, X, y = _tiny_model_and_data()
    part = BlockPartitioner(m, "layer", 0)
    g = reference_gradient(m, theta, X, y)                      # Eq. 10a
    g_blocks = part.split(g)
    bid = part.block_ids[0]
    delta_vec = 1e-3 * torch.randn_like(g_blocks[bid])
    delta_state = part.merge({bid: delta_vec})
    eta = 1.0
    u_hat = first_order_usefulness(g_blocks[bid], delta_vec, eta)     # Eq. 10c
    u_exact = exact_usefulness(m, theta, delta_state, X, y, eta)      # Eq. 7–9
    assert u_hat == pytest.approx(u_exact, abs=5e-4)


def test_usefulness_normalization():
    assert normalize_usefulness(0.0, 50.0) == pytest.approx(0.5)   # Eq. 10
    assert normalize_usefulness(1.0, 50.0) > 0.99
    assert normalize_usefulness(-1.0, 50.0) < 0.01


# ---------------------------------------------------------------- Redundancy
def test_redundancy_in_span_is_one():
    """A block lying inside the remaining-client span must give R ≈ 1."""
    b1, b2 = torch.randn(40), torch.randn(40)
    target = 0.3 * b1 - 0.7 * b2
    blocks = {0: target, 1: b1, 2: b2}
    Q = remaining_client_basis(blocks, exclude=0)     # Eq. 11 + QR
    r = redundancy_score(target, Q)                   # Eq. 12–13
    assert r == pytest.approx(1.0, abs=1e-6)


def test_redundancy_orthogonal_is_zero():
    d = 40
    e0, e1, e2 = torch.zeros(d), torch.zeros(d), torch.zeros(d)
    e0[0], e1[1], e2[2] = 1.0, 1.0, 1.0
    blocks = {0: e0, 1: e1, 2: e2}
    Q = remaining_client_basis(blocks, exclude=0)
    assert redundancy_score(e0, Q) == pytest.approx(0.0, abs=1e-10)


def test_redundancy_range_and_duplicate_columns():
    """Rank-deficient support (duplicated clients) must stay stable in [0,1]."""
    v = torch.randn(30)
    blocks = {0: torch.randn(30), 1: v, 2: v.clone(), 3: v.clone()}
    Q = remaining_client_basis(blocks, exclude=0)
    assert Q.shape[1] == 1  # duplicates collapse to one basis direction
    r = redundancy_score(blocks[0], Q)
    assert 0.0 <= r <= 1.0


# ---------------------------------------------------------------- LOCS
def test_locs_identical_representations_are_stable():
    h = torch.randn(20, 8)
    d = loo_distance(h, h.clone())            # Eq. 21
    assert d == pytest.approx(0.0, abs=1e-10)
    assert stability_score(d, 10.0) == pytest.approx(1.0)   # Eq. 22


def test_locs_distance_grows_with_perturbation():
    h = torch.randn(20, 8)
    d_small = loo_distance(h, h + 0.01 * torch.randn_like(h))
    d_big = loo_distance(h, h + 1.0 * torch.randn_like(h))
    assert d_big > d_small
    assert stability_score(d_big, 10.0) < stability_score(d_small, 10.0)


def test_differentiable_locs_has_nonzero_theta_s_gradient():
    model = MLP(6, 3, hidden=[8])
    partitioner = BlockPartitioner(model, "layer", 0)
    theta_s = {
        name: value.clone().requires_grad_(True)
        for name, value in model.state_dict().items()
    }
    masked_updates = {
        client_id: {
            name: 0.03 * torch.randn_like(value)
            for name, value in model.state_dict().items()
        }
        for client_id in range(3)
    }
    weights = {client_id: 1.0 / 3.0 for client_id in masked_updates}
    audited_pairs = [
        (client_id, block_id)
        for client_id in masked_updates
        for block_id in partitioner.block_ids
    ]
    loss = differentiable_locs_loss(
        RepresentationProbe(model, partitioner),
        theta_s,
        masked_updates,
        weights,
        audited_pairs,
        torch.randn(24, 6),
        eta=1.0,
    )
    gradients = torch.autograd.grad(0.1 * loss, list(theta_s.values()))
    gradient_norm = torch.sqrt(sum(gradient.pow(2).sum() for gradient in gradients))
    assert torch.isfinite(loss)
    assert loss > 0.0
    assert torch.isfinite(gradient_norm)
    assert gradient_norm > 0.0


def _server_objective_fixture(lambda_s):
    model = MLP(6, 3, hidden=[8])
    cfg = {
        "seed": 0,
        "federation": {"lr": 0.05},
        "blocks": {"scheme": "layer", "n_groups": 0},
        "router": {"lambda_s": lambda_s},
    }
    X_ref = torch.randn(24, 6)
    y_ref = torch.randint(0, 3, (24,))
    server = FederatedServer(cfg, model, [], X_ref, y_ref)
    theta_before = {name: value.clone() for name, value in server.theta_s.items()}
    deltas = {
        client_id: {
            name: 0.02 * torch.randn_like(value)
            for name, value in theta_before.items()
        }
        for client_id in range(3)
    }
    weights = {client_id: 1.0 / 3.0 for client_id in deltas}
    routed = router_shared_update(theta_before, deltas, weights)
    return server, theta_before, deltas, weights, routed


def test_lambda_zero_preserves_legacy_shared_update():
    server, theta_before, deltas, weights, routed = _server_objective_fixture(0.0)
    updated, metrics = server._server_objective_step(
        theta_before, theta_before, routed, deltas, weights, 0.25
    )
    assert all(torch.equal(updated[name], routed[name]) for name in routed)
    assert metrics["server_objective_applied"] == 0.0
    assert metrics["locs_gradient_norm"] == 0.0
    assert metrics["total_loss"] == metrics["task_loss"]


def test_positive_lambda_backpropagates_total_loss_to_theta_s():
    server, theta_before, deltas, weights, routed = _server_objective_fixture(0.1)
    audited_pairs = tuple(
        (client_id, block_id)
        for client_id in deltas
        for block_id in server.partitioner.block_ids
    )
    server.router.last_locs_context = LOCSOptimizationContext(
        masked_updates=deltas,
        weights=weights,
        audited_pairs=audited_pairs,
        eta=1.0,
        eps=1e-8,
    )
    updated, metrics = server._server_objective_step(
        theta_before, theta_before, routed, deltas, weights, 0.25
    )
    assert metrics["server_objective_applied"] == 1.0
    assert np.isfinite(list(metrics.values())).all()
    assert metrics["locs_gradient_norm"] > 0.0
    assert metrics["total_loss"] == pytest.approx(
        metrics["task_loss"] + 0.1 * metrics["locs_penalty"]
    )
    assert any(not torch.equal(updated[name], routed[name]) for name in routed)
    assert all(torch.isfinite(value).all() for value in updated.values())


def test_positive_lambda_non_audit_round_uses_zero_locs_term():
    server, theta_before, deltas, weights, routed = _server_objective_fixture(0.1)
    server.router.last_locs_context = LOCSOptimizationContext(
        masked_updates=deltas,
        weights=weights,
        audited_pairs=(),
        eta=1.0,
        eps=1e-8,
    )
    updated, metrics = server._server_objective_step(
        theta_before, theta_before, routed, deltas, weights, 0.0
    )
    assert metrics["server_objective_applied"] == 1.0
    assert metrics["locs_penalty"] == 0.0
    assert metrics["locs_gradient_norm"] == 0.0
    assert metrics["total_loss"] == metrics["task_loss"]
    assert any(not torch.equal(updated[name], routed[name]) for name in routed)


# ---------------------------------------------------------------- Routing
def test_sharedness_redundancy_gates():
    """Doc's Sec. 5 worked example: A=0.30, U=0.90, R=0.10, α=0.5 → S=0.06."""
    s = initial_sharedness(0.10, 0.30, 0.90, 0.5)   # Eq. 25
    assert s == pytest.approx(0.06, abs=1e-9)


def test_split_identity():
    """Eq. 28 — Δ^shared + Δ^erase = Δ exactly."""
    v = torch.randn(100)
    for m in (0.0, 0.2, 0.5, 0.9, 1.0):
        sh, er = split_block(v, m)                  # Eq. 28
        assert torch.allclose(sh + er, v, atol=1e-7)


def test_masks_monotone_in_score():
    m_low = final_mask(final_sharedness(0.1, 0.1), kappa=12.0, tau=0.3)   # Eqs. 26–27
    m_high = final_mask(final_sharedness(1.0, 0.9), kappa=12.0, tau=0.3)
    assert m_low < 0.5 < m_high


def test_audit_schedule():
    # Eq. 24 — scheduled audit
    assert audit_due(t=0, T_R=5, S_tilde=0.9, tau=0.3, delta=0.05)
    assert audit_due(t=5, T_R=5, S_tilde=0.9, tau=0.3, delta=0.05)
    assert not audit_due(t=3, T_R=5, S_tilde=0.9, tau=0.3, delta=0.05)
    # Eq. 24 — uncertainty-triggered audit
    assert audit_due(t=3, T_R=5, S_tilde=0.31, tau=0.3, delta=0.05)
    st = provisional_score(R_old=1.0, I_old=1.0, A=0.3, U=0.3, alpha=0.5)  # Eq. 23
    assert st == pytest.approx(0.3)


# ---------------------------------------------------------------- Blocks
def test_block_partition_roundtrip():
    m = MLP(6, 3, hidden=[8, 4])
    for scheme, k in [("layer", 0), ("layer_group", 2), ("chunk", 3)]:
        part = BlockPartitioner(m, scheme, k)
        state = {n: torch.randn_like(v) for n, v in m.state_dict().items()}
        blocks = part.split(state)                  # Eq. 7
        back = part.merge(blocks)
        for n in state:
            assert torch.allclose(state[n], back[n], atol=1e-7), (scheme, n)


# ---------------------------------------------------------------- Detachment
def test_structural_detachment_identity():
    """Eq. 32 — theta_eff^{-i} contains only retained residuals."""
    m = MLP(6, 3, hidden=[8])
    part = BlockPartitioner(m, "layer", 0)
    theta_s = {n: torch.randn_like(v) for n, v in m.state_dict().items()}
    mem = ErasableMemory(part)
    residuals = {}
    for cid in range(3):
        blocks = {bid: torch.randn(part.split(theta_s)[bid].shape[0]) for bid in part.block_ids}
        mem.update(cid, blocks)                     # Eq. 30
        residuals[cid] = part.merge(blocks)

    theta_unlearned, _ = structural_detach(theta_s, mem, client_id=1, mode="delete")  # Eq. 32
    for n in theta_s:
        expected = theta_s[n] + residuals[0][n] + residuals[2][n]   # Eq. 32
        assert torch.allclose(theta_unlearned[n], expected, atol=1e-6)
    assert mem.get(1) is None                       # E_1 → ∅


def test_deactivation_gate():
    """The optional gate disconnects E_i while retaining its checkpoint."""
    m = MLP(6, 3, hidden=[8])
    part = BlockPartitioner(m, "layer", 0)
    theta_s = {n: torch.zeros_like(v) for n, v in m.state_dict().items()}
    mem = ErasableMemory(part)
    blocks = {bid: torch.ones(part.split(theta_s)[bid].shape[0]) for bid in part.block_ids}
    mem.update(0, blocks)
    theta_unlearned, _ = structural_detach(theta_s, mem, client_id=0, mode="deactivate")
    for n in theta_unlearned:
        assert torch.allclose(theta_unlearned[n], torch.zeros_like(theta_unlearned[n]))
    assert mem.get(0) is not None       # still stored
    assert mem.gate(0) == 0.0           # but disconnected
    assert mem.size_bytes(0) > 0


def test_effective_model_reconstruction():
    """Eq. 31 — theta_eff = theta_s + sum_i E_i."""
    m = MLP(6, 3, hidden=[8])
    part = BlockPartitioner(m, "layer", 0)
    theta_s = {n: torch.randn_like(v) for n, v in m.state_dict().items()}
    mem = ErasableMemory(part)
    total = {n: theta_s[n].clone() for n in theta_s}
    for cid in range(2):
        blocks = {bid: torch.randn(part.split(theta_s)[bid].shape[0]) for bid in part.block_ids}
        mem.update(cid, blocks)
        merged = part.merge(blocks)
        for n in total:
            total[n] += merged[n]
    eff = effective_model(theta_s, mem)
    for n in total:
        assert torch.allclose(eff[n], total[n], atol=1e-6)


def test_preview_detach_is_exact_and_non_mutating():
    """Safety validation previews Eq. 32 without executing deletion."""
    m = MLP(6, 3, hidden=[8])
    part = BlockPartitioner(m, "layer", 0)
    theta_s = {n: torch.randn_like(v) for n, v in m.state_dict().items()}
    mem = ErasableMemory(part)
    residuals = {}
    for cid in range(2):
        blocks = {
            bid: torch.randn(part.split(theta_s)[bid].shape[0])
            for bid in part.block_ids
        }
        mem.update(cid, blocks)
        residuals[cid] = part.merge(blocks)

    preview = preview_detach(theta_s, mem, client_id=0)
    for name in theta_s:
        assert torch.allclose(
            preview[name], theta_s[name] + residuals[1][name], atol=1e-6
        )
    assert mem.get(0) is not None
    assert mem.gate(0) == 1.0


def test_deletion_aware_checkpoint_ranking_prioritizes_safety():
    unsafe_high_pre = {
        "safe": False, "pre_score": 0.95, "deletion_score": 0.60,
    }
    safe_lower_pre = {
        "safe": True, "pre_score": 0.90, "deletion_score": 0.86,
    }
    safe_better_post = {
        "safe": True, "pre_score": 0.89, "deletion_score": 0.88,
    }
    assert deletion_candidate_better(safe_lower_pre, unsafe_high_pre, 0.001)
    assert not deletion_candidate_better(unsafe_high_pre, safe_lower_pre, 0.001)
    assert deletion_candidate_better(safe_better_post, safe_lower_pre, 0.001)


def test_erasable_memory_checkpoint_roundtrip():
    """Persisted E_i must reproduce the same model and allow later deletion."""
    m = MLP(6, 3, hidden=[8])
    part = BlockPartitioner(m, "layer", 0)
    theta_s = {n: torch.randn_like(v) for n, v in m.state_dict().items()}
    original = ErasableMemory(part)
    for cid in range(2):
        blocks = {
            bid: torch.randn(part.split(theta_s)[bid].shape[0])
            for bid in part.block_ids
        }
        original.update(cid, blocks)

    restored = ErasableMemory(part)
    restored.load_state_dict(original.state_dict())
    before_a = effective_model(theta_s, original)
    before_b = effective_model(theta_s, restored)
    for n in theta_s:
        assert torch.allclose(before_a[n], before_b[n], atol=1e-7)

    after, _ = structural_detach(theta_s, restored, client_id=0, mode="delete")
    expected = {n: theta_s[n] + original.state_dict_of(1)[n] for n in theta_s}
    for n in theta_s:
        assert torch.allclose(after[n], expected[n], atol=1e-7)


# ---------------------------------------------------------------- Partition
def test_dirichlet_partition_preserves_labels():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=2000)
    train_idx = np.arange(2000)
    parts = dirichlet_partition(y, train_idx, n_clients=4, beta=0.5, min_per_client=20, rng=rng)
    all_idx = np.concatenate(parts)
    assert len(all_idx) == len(np.unique(all_idx)) == 2000   # exact cover, no dup
    assert set(np.unique(y[all_idx])) == set(range(5))       # every class kept
    sizes = np.array([[np.sum(y[p] == c) for c in range(5)] for p in parts], dtype=float)
    props = sizes / sizes.sum(axis=1, keepdims=True)
    assert props.std(axis=0).mean() > 0.02                   # actually non-IID


def test_js_distance_is_square_root_of_per_sample_divergence():
    torch.manual_seed(0)
    model = MLP(6, 3, [8])
    theta_a = {n: p.detach().clone() for n, p in model.state_dict().items()}
    theta_b = {n: p + 0.3 * torch.randn_like(p) for n, p in theta_a.items()}
    X = torch.randn(1, 6)  # one sample: mean of sqrt == sqrt of mean
    d = js_distance(model, theta_a, theta_b, X)
    assert d == pytest.approx(js_divergence(model, theta_a, theta_b, X) ** 0.5, rel=1e-5)
    assert js_distance(model, theta_a, theta_a, torch.randn(4, 6)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("path", [
    "configs/datasense.yaml", "configs/edge_iiotset.yaml",
])
def test_real_data_configs_follow_section_6_1(path):
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    summary = {
        "all_configured_rows_used": True,
        "matches_expected_class_set": True,
        "class_names": ["benign", "attack"],
    }
    alignment = paper_alignment_summary(cfg, summary)
    assert alignment["matches_declared_paper_profile"], alignment["deviations"]
    assert cfg["model"]["name"] == "residual_mlp"
    assert cfg["federation"]["rounds"] == 40
    assert cfg["router"]["tau"] == 0.15
