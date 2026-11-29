# Disaster Message Lab

Repository: https://github.com/victorhuii/disaster-message-lab

## Website description

A duplicate-aware multilabel text-classification lab with reproducible ETL, validation-only threshold selection and explicit unsupported-label coverage.

![Measured results](assets/evaluation.png)

[SVG image](assets/evaluation.svg)

## Implementation contribution

Independent implementation inspired by Sajal Sharma’s portfolio. Schema-checked CSV ETL, duplicate-aware grouping before data splitting, SQLite persistence, training-only TF-IDF 1–2 grams, imbalanced binary logistic models and multilabel evaluation. A majority-label baseline is compared with 35 class-balanced logistic models. Per-label F1 thresholds use validation data only; labels with fewer than five validation positives retain .5. All individual precision/recall/F1/support values and unsupported-label counts are published.

## Measured evidence

- majority: test micro F1 0.3610, macro F1 0.0248.
- tfidf_logistic: test micro F1 0.6691, macro F1 0.4690.

25,888 normalized groups; 15,532/5,178/5,178 training/validation/test groups. 36 ambiguous IDs and 188 invalid/nonbinary rows excluded; 68 duplicate texts consolidated. Learned 35 of 36 labels; child_alone has no training or test positives and is explicitly unsupported.

## Resume bullets

- Built duplicate-aware CSV-to-SQLite ETL and training-only TF-IDF multilabel classification over 25,888 normalized message groups.
- Evaluated 35 supported labels on 5,178 held-out groups, recording micro F1 0.6691 and macro F1 0.4690, with validation thresholds and unsupported-label disclosure.

## Limits and attribution

No emergency dispatch or safety-critical use. Scores are uncalibrated. Unknown nonbinary labels are excluded rather than assumed positive; grouping duplicate text unions binary annotations and can preserve annotation noise. Aggregate metrics cover 35 supported labels, with child_alone excluded and its zero support disclosed. Random message-group splits do not establish future-disaster, language or location generalization. Dataset rights/lineage are not fully documented upstream; raw messages, SQLite and model artifacts remain local and are not redistributed.

Inspired by the [Disaster Message Classifier](https://github.com/sajal2692/disaster-message-classifier) linked from Sajal Sharma’s portfolio. That separate repository did not expose a LICENSE file during review; no source code was copied or relicensed. This project is an independent implementation. Public message/category CSVs are cached from its data/ directory and source hashes are recorded. The upstream describes a Udacity/Figure Eight disaster-response learning task. No ownership of the data or original project is claimed.

## Working hosted classifier

[Classify a new message](https://disaster-message-lab.pages.dev) without installing Python. Added browser TF-IDF/logistic inference, fixed-model integrity checking, worker isolation, input validation and supported-label display. Twenty Python-reference messages verify all 35 scores/threshold decisions within 0.000000000001, plus actual form/worker tests. The original held-out F1 figures remain unchanged; no new evaluation or training was performed.
