# Deployment

[Open the working classifier](https://disaster-message-lab.pages.dev). The page evaluates new messages with the same frozen model in a local browser worker. It is no longer a recorded-only report.

## Cloudflare Pages

- Root: repository root.
- Build: `python3 scripts/build_demo.py`.
- Output: `site`.
- Backend, database, API keys, Python runtime and training: none.

The public numeric model is approximately 2.8 MB of coefficients plus vocabulary/IDF metadata. Messages are processed on the device and are not uploaded. Raw message CSVs, SQLite and `runtime/model.pkl` are not served. Dataset origin and the bundled stopword-license notice are linked in [attribution](../ATTRIBUTION.md).

```sh
npm ci --ignore-scripts
npm test
python3 scripts/build_demo.py
python3 scripts/check_demo.py
npx wrangler pages deploy --force site --project-name disaster-message-lab --branch main
```

Direct uploads must be published again after changes. CI tests and packages the app without Cloudflare secrets. `--force` selects Pages rather than Wrangler’s automatic Workers migration.

## Refreshing the model

Use `scripts/export_browser.py --checkpoint PATH` only with the trusted existing local artifact. This development-only step exports numeric parameters and independent Python reference messages. It does not retrain, retune thresholds or rerun the held-out evaluation. Commit model metadata, coefficients and reference fixtures together. Normal builds never deserialize a pickle.

## Checks and limits

All 35 scores/threshold decisions match Python within 0.000000000001 on 20 hand-written and Unicode-edge inputs. Tests exercise actual worker initialization/prediction/errors and the actual form on changed text. Blank, nonstring, extra-field and over-3,000-character inputs are rejected. Unsupported labels remain explicit, and unmatched vocabulary is reported as intercept-only output.

This is an English-language research classifier, not emergency routing. Soft scores are uncalibrated and historical F1 does not establish future-event performance. Actual browser/device visual QA is separate from DOM/worker/numerical testing.
