# Design choices

Disaster Message Lab — implementation rationale and tradeoffs.

| Choice | Why it fits this project | Cost or boundary |
| --- | --- | --- |
| Group duplicate text before splitting | Avoid identical normalized messages appearing in training and evaluation. | Unioned annotations can preserve labeling noise. |
| Class-balanced linear models and validation thresholds | Handle imbalanced labels with inexpensive, inspectable models. | Scores are uncalibrated and thresholds are sample-dependent. |
| Publish unsupported labels and per-label metrics | Expose the all-zero child_alone label and aggregate coverage. | Research labels are not emergency dispatch or safety decisions. |

## Evidence and scope

35 supported labels; held-out micro F1 0.6691 and macro F1 0.4690. English translated corpus and unsupported-label limits; no source copied from the unlicensed linked upstream repo.

Ownership: **Independent educational study**. Attribution and source notices remain in the [README](../README.md).

See [architecture](ARCHITECTURE.md) and [portfolio notes](PORTFOLIO.md) for implementation details and existing evidence. This documentation update does not add a new benchmark or training run.
