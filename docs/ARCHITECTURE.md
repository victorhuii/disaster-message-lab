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

## Hosted browser classifier

`browser/model.json` contains the same vocabulary, IDF, stopword set, intercepts, validation-selected thresholds and label coverage as the frozen local artifact. `browser/coefficients.bin` holds float64 fitted coefficients. `browser/core.mjs` reproduces lowercase Unicode word tokenization, stopword removal, word 1–2 grams, count × IDF weighting, L2 normalization, logistic scores and the original per-label decisions.

`browser/worker.mjs` verifies the coefficient digest and runs new messages outside the UI thread. The form passes text only to this local worker. Raw messages/SQLite/pickle files are not included. The browser parameters are deliberately public for client inference; original held-out metrics and training choices are unchanged.

All 35 scores and threshold decisions match Python on 20 hand-written/Unicode edge messages to less than 0.000000000001. Tests also drive the actual worker and actual form, check rejected messages and expose unsupported labels. This checks the port, not a new classifier-quality study.
