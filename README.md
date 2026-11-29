# Disaster Message Lab

<!-- project-navigation:start -->
[Architecture](docs/ARCHITECTURE.md) · [Design choices](docs/DECISIONS.md) · [Portfolio](docs/PORTFOLIO.md) · [Demo and deployment](docs/DEPLOYMENT.md) · [Open app](https://disaster-message-lab.pages.dev)
<!-- project-navigation:end -->

A duplicate-aware multilabel text-classification lab with reproducible ETL, validation-only threshold selection and explicit unsupported-label coverage.

## Use online

[Open the working message classifier](https://disaster-message-lab.pages.dev). Type a new English message and run the frozen TF-IDF/logistic model on your device. There is no message upload, Python installation, backend or paid API. Outputs remain research labels, not emergency-routing decisions.

## Run locally

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python server.py --port 8784
```

Open http://127.0.0.1:8784. Setup/training commands below are explicit; the server never trains or downloads on startup. Model artifacts are trusted local files only, never downloaded pickles.

## Fetch and train once

```sh
python etl.py
python train.py
```

ETL writes runtime/messages.sqlite. Models and fitted vocabulary stay in runtime/model.pkl. The server performs inference only. A local ledger prevents accidental repeat final evaluations; preserve it and disclose replicated studies.

## Learning concepts

Schema-checked CSV ETL, duplicate-aware grouping before data splitting, SQLite persistence, training-only TF-IDF 1–2 grams, imbalanced binary logistic models and multilabel evaluation. A majority-label baseline is compared with 35 class-balanced logistic models. Per-label F1 thresholds use validation data only; labels with fewer than five validation positives retain .5. All individual precision/recall/F1/support values and unsupported-label counts are published.

## Recorded results

- majority: test micro F1 0.3610, macro F1 0.0248.
- tfidf_logistic: test micro F1 0.6691, macro F1 0.4690.

25,888 normalized groups; 15,532/5,178/5,178 training/validation/test groups. 36 ambiguous IDs and 188 invalid/nonbinary rows excluded; 68 duplicate texts consolidated. Learned 35 of 36 labels; child_alone has no training or test positives and is explicitly unsupported.

![Recorded evaluation figure](docs/assets/evaluation.png)

## Data and attribution

Inspired by the [Disaster Message Classifier](https://github.com/sajal2692/disaster-message-classifier) linked from Sajal Sharma’s portfolio. That separate repository did not expose a LICENSE file during review; no source code was copied or relicensed. This project is an independent implementation. Public message/category CSVs are cached from its data/ directory and source hashes are recorded. The upstream describes a Udacity/Figure Eight disaster-response learning task. No ownership of the data or original project is claimed.

No emergency dispatch or safety-critical use. Scores are uncalibrated. Unknown nonbinary labels are excluded rather than assumed positive; grouping duplicate text unions binary annotations and can preserve annotation noise. Aggregate metrics cover 35 supported labels, with child_alone excluded and its zero support disclosed. Random message-group splits do not establish future-disaster, language or location generalization. Dataset rights/lineage are not fully documented upstream; raw messages, SQLite and model artifacts remain local and are not redistributed.

See [full results](docs/RESULTS.md), [machine-readable evaluation](docs/evaluation.json), [portfolio copy](docs/PORTFOLIO.md), [scope](PROJECT_SCOPE.md), and [attribution](ATTRIBUTION.md).

## Checks

```sh
python -m unittest discover -s tests -v
node --check web/app.js
```

CI checks numerical/input behavior and real local HTTP routes. Raw data and local artifacts stay under ignored `runtime/`. The figure is generated from recorded evaluation, not a browser screenshot. Browser visual verification, when unavailable, is not claimed.

## Regenerate figures

```sh
python plot.py
```

Uses the recorded aggregate evaluation, without fetching data or retraining. Optional CNN example strips require the local training-produced fixture.

## Browser model and original data credit

The browser serves derived numeric coefficients, vocabulary/IDF and thresholds, not raw messages or a Python pickle. The original collection is documented by [its author](https://github.com/rmunro/disaster_response_messages), whose repository publishes an attribution license. The frozen study still uses the earlier cited Udacity-formatted copy; no data or model was replaced for hosting. See [attribution](ATTRIBUTION.md) and [browser architecture](docs/ARCHITECTURE.md).
