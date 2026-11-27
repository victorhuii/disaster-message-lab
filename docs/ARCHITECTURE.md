# Architecture

Duplicate-aware ETL and multilabel TF-IDF classification with validation thresholds and explicit label coverage.

## Data flow

```mermaid
flowchart TD
    n0["Cached message and category tables"]
    n1["Ambiguous-ID and label audit"]
    n2["Normalized duplicate groups and SQLite"]
    n3["Train-only TF-IDF and logistic models"]
    n4["Validation thresholds then held-out reporting"]
    n5["Local research-label API"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

## Source map

- [etl.py](../etl.py)
- [train.py](../train.py)
- [lab.py](../lab.py)
- [server.py](../server.py)
- [web/app.js](../web/app.js)

## Evidence and boundaries

35 supported labels; held-out micro F1 0.6691 and macro F1 0.4690. English translated corpus and unsupported-label limits; no source copied from the unlicensed linked upstream repo.

See [setup and recorded results](../README.md), [design choices](DECISIONS.md), and [portfolio notes](PORTFOLIO.md).
