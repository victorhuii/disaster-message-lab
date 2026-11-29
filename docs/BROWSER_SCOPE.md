# Working browser classifier

Replace the report-only page with the existing frozen TF-IDF/logistic classifier running on new visitor messages. Export numeric fitted coefficients, vocabulary, IDF, stopwords and selected thresholds; keep raw messages, SQLite and Python pickle local. No training, paid service or runtime Python installation.

Acceptance: match the original tokenization/ngrams/normalization and all 35 classifier scores/decisions against Python-reference hand-written/Unicode edge inputs; preserve unsupported labels and uncalibrated-score limits; exercise actual worker and form; reject blank/oversized messages; package, publish and check the existing Pages URL.
