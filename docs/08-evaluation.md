# 8. Evaluation

**In one sentence:** each run measures how well the model classifies, how close
the unlearned model is to a retrained one, whether the forgotten client can
still be detected, and what it all costs.

| Component | File |
|-----------|------|
| Classification metrics and cost tracking | `evaluation/metrics.py` |
| Unlearning verification metrics | `unlearning/verification.py` |

## Which data each measurement uses

| Data | Default size | Used for |
|------|--------------|----------|
| Global test set | 20% of rows (`test_fraction`) | Accuracy and F1 before, after, and for the retrained model; JS distance and divergence |
| Retained clients' data | All clients except the forgotten one | Retain accuracy after unlearning |
| Forgotten client's data | The forgotten client's rows | Accuracy before and after; "members" in membership inference |
| Server reference set | 5% of rows (`ref_fraction`) | Routing signals, server objective, early stopping. Not reported as a result. |

## Classification metrics

`classification_report(model, θ, X, y, class_names)` returns:

| Field | Meaning |
|-------|---------|
| `accuracy`, `balanced_accuracy` | Overall and class-balanced accuracy |
| `precision_macro`, `recall_macro`, `f1_macro` | Unweighted class averages |
| `precision_weighted`, `recall_weighted`, `f1_weighted` | Averages weighted by class size |
| `matthews_corrcoef`, `cohen_kappa` | Chance-corrected agreement |
| `log_loss` | Cross-entropy of the probabilities |
| `confusion_matrix` | Counts, rows are true classes |
| `per_class` | Precision, recall, F1, support per class |
| `roc_auc_ovr_macro`, `roc_auc_ovr_weighted` | One-vs-rest ROC-AUC; `null` if the evaluated subset lacks some classes |
| `attack_precision`, `attack_recall`, `attack_matthews_corrcoef`, `false_positive_rate` | Binary intrusion-detection view (below) |

### Binary attack view

The class named `benign` or `normal` (case-insensitive) is the negative class;
every other class counts as an attack. These four fields are `null` when the
label set has no such class, as in the `ciciot2025` dataset, because they have
no defensible definition without a negative class. Class index 0 is never
assumed to be benign.

## Unlearning quality

| Metric | Definition | Reading |
|--------|------------|---------|
| Retain accuracy | Accuracy of the unlearned model on the retained clients' data | Should stay high |
| Forgotten-client accuracy | Accuracy on the forgotten client's rows, before and after | Compare with the retrained model |
| JS distance to retrain | Mean Jensen-Shannon distance (square root of the JS divergence) between the softmax outputs of the unlearned and retrained models on the test set; this is the paper metric. The divergence is also saved | 0 means identical predictions |
| Parameter distance to retrain | L2 distance between the two parameter sets | Smaller is closer |
| Membership-inference AUC | ROC-AUC of an attack that scores each row by the probability the model gives its true class. Forgotten-client rows are "members", test rows are "non-members". | Near 0.5 means weak evidence of membership; the retrained model's value is the reference |
| Speedup | `retrain_seconds / unlearning_seconds` | How much faster detachment is |

## Cost metrics

`CostTracker` accumulates over the run:

| Field | Meaning |
|-------|---------|
| `communication_bytes` | Each round: bytes of the uploaded updates plus bytes of `θ_eff` sent to each participating client |
| `server_routing_seconds` | Time in routing and the server objective step |
| `deletion_validation_seconds` | Time spent previewing deletions for checkpoint selection |
| `server_overhead_seconds` | Sum of the two above |
| `erasable_memory_bytes_total` | Storage of the erasable memory |

`erasable_memory_bytes_total` is read **after** Phase II, so it excludes the
forgotten client's memory. `unlearning_seconds` covers only the detachment
call.

## Routing diagnostics

Means over all routing records: `agreement_score_mean`,
`usefulness_score_mean`, `redundancy_score_mean`, `locs_stability_mean`,
`shared_ratio`, `erasable_ratio`, `audit_rate`. `usefulness_calibration_mae` is
the mean gap between first-order and exact usefulness when
`router.exact_usefulness_check` is on, and 0 otherwise. Meanings:
[Knowledge Router](06-router.md).

## Verification registry

`unlearning/verification.py` exposes `VERIFIERS`, a dictionary of the three
functions (`js_divergence`, `js_distance`, `parameter_distance`, `membership_inference_auc`)
to make adding a metric easy. `main.py` currently calls the functions
directly.
