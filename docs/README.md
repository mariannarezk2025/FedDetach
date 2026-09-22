# FedDetach Documentation

FedDetach trains a federated model so that any one client can be removed later
**without retraining**. During training, a server-side *Knowledge Router*
splits each client's update into a **shared** part (kept in the model) and an
**erasable** part (stored separately for that client). Forgetting a client
means deleting its erasable part.

This folder documents every component of the implementation, from data loading
to evaluation. Each page is short and can be read on its own.

## Reading order

| # | Page | What it explains |
|---|------|------------------|
| 1 | [Overview](01-overview.md) | The idea, the two models, and one training round |
| 2 | [Getting started](02-getting-started.md) | Install, run the tests, run a first experiment |
| 3 | [Architecture](03-architecture.md) | Repository layout, data flow, equation-to-code map |
| 4 | [Data](04-data.md) | Datasets, preprocessing, and how clients receive data |
| 5 | [Training](05-training.md) | Model, blocks, clients, server, aggregation, early stopping |
| 6 | [Knowledge Router](06-router.md) | The four signals and how an update is split |
| 7 | [Unlearning](07-unlearning.md) | Erasable memory and structural detachment |
| 8 | [Evaluation](08-evaluation.md) | Metrics for accuracy, forgetting quality, and cost |
| 9 | [Experiments](09-experiments.md) | Run matrix, aggregation, figures, paper-profile checks |
| 10 | [Configuration](10-configuration.md) | Every configuration key |
| 11 | [Outputs](11-outputs.md) | Every file a run writes and what it contains |
| 12 | [Development](12-development.md) | Tests, extension points, troubleshooting |
| 13 | [Glossary](13-glossary.md) | Symbols and terms |

Suggested paths:

- **Understanding the method:** pages 1, 3, 6, 7.
- **Reproducing results:** pages 2, 9, 10, 11.
- **Changing the code:** pages 3 and 12, then the page for the component.

## Conventions

- **Equation numbers** ("Eq. 29") are the manuscript numbers recorded in the
  code comments and docstrings. The code is the reference if a number differs.
- **Paths** are relative to the repository root. Commands work in PowerShell
  and in a Unix shell unless a note says otherwise.
- **Symbols** such as `θ_s` and `E_i` are defined in the [glossary](13-glossary.md).

## Scope

Included: full FedDetach training with selective auditing, structural
detachment, persistent erasable memory, a differentiable server-side LOCS
objective, a full-retraining comparison, three real-dataset adapters plus a
synthetic dataset, and diagnostics and plotting tools.

Not included: external unlearning baselines and the manuscript's
ablation and sensitivity suites.

The top-level [README](../README.md) remains the quick reference for dataset
downloads and the declared paper training profile.
