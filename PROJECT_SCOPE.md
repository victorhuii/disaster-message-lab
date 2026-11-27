# Disaster Message Lab

Independent implementation of public disaster-message multilabel learning; no source code copied from the separately linked upstream repo, which exposes no license file. Cache message/category CSVs locally. Deduplicate identical ID records; exclude IDs with conflicting message/category variants; exclude missing/nonbinary label rows. Group normalized duplicate message text before splitting and union its binary annotations. Split groups 60/20/20 train/validation/test seed 42. TF-IDF word 1-2 grams, max 10,000 features, train-only fitting. Compare majority-label baseline with independent binary class-balanced logistic models (C=1, liblinear, max_iter=300). Learn labels with >=20 positives and >=20 negatives in training; publish excluded labels and support. Choose per-label thresholds from .1.. .7 using validation F1 when >=5 validation positives, otherwise .5. Evaluate once on test; report per-label precision/recall/F1 and micro/macro metrics over supported labels, plus full coverage table. SQLite ETL output, trusted local artifacts, no automatic startup training. Educational classification only, never emergency routing.

## Acceptance

- Independent runnable local app, bounded inputs and explicit errors.
- Frozen evaluation choices, meaningful checks and recorded results.
- Source provenance, attribution, honest limits and portfolio Markdown/figures.
- Minimal off-white/navy/teal UI; no paid APIs or live services required after setup.
- Lightweight CI, separate Desktop/GitHub repo, lowercase milestone commits.
