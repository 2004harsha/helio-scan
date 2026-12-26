# HelioScan - helio-scan-jvqc.netlify.app

Photo-based fault triage for solar panels. Drop in inspection photos and get a diagnosis, a confidence you can act on, a heatmap of the evidence, and a repair queue ordered by urgency.

Six conditions: bird droppings, clean, dust, electrical damage, physical damage, snow.

## Run it

The trained model is included, so there is nothing to train.

- **Windows:** double-click `run.bat`
- **Mac, Linux:** install [Python](https://www.python.org/downloads/) 3.10 or newer, then run `sh run.sh`

The first start needs internet to install packages. The app opens at <http://127.0.0.1:8000>. Full steps, fixes for common problems and how to train again are in [TRAINING.md](TRAINING.md).

## Put it online

The `docs/` folder is a static version that runs the CNN in the visitor's browser with ONNX Runtime Web. It is ready for GitHub Pages or Netlify: see [DEPLOY.md](DEPLOY.md).

## Results

ResNet-18, fine-tuned, measured on 117 held-out photos:

| Measure | Result |
|---|---|
| Faulty panels flagged as faulty (recall) | 95.5% |
| Fault alarms that were right (precision) | 94.4% |
| Exact condition right, out of six | 79.5% (95% CI 71.8% to 87.2%) |
| Macro-F1 | 0.78 |
| Speed | 30 ms per photo on an Apple M4 CPU |
| Model file | 46 MB |

The audit removed 87 exact copies and 8 photos with contradictory labels from the 885 originals. Physical damage is the weakest class (F1 0.59, 63 photos in total). Blurred photos drop accuracy to 61%. Confidence calibration did not help on the test set (ECE 6% before, 10% after), so treat the confidence as a guide.

## How it is built

```
photos → FastAPI → preprocessing → exported PyTorch model → diagnosis + heatmap
                                                                    ↓
             web UI  ←  priority and loss estimate  ←  SQLite inspection log
```

| Folder | What it does |
|---|---|
| `web/` | Interface in plain HTML, CSS and JavaScript. No build step, no external assets |
| `helioscan/` | API, inference, storage, priority and impact rules |
| `ml/` | Dataset download and audit, training, evaluation, export |
| `docs/` | The online version, generated from `web/` and the model |
| `tests/` | API, data-splitting and metric tests |

Choices worth knowing about:

- **No leakage between splits.** The dataset was scraped from the web and may repeat photos. Exact copies are dropped, contradictory labels removed, and near-duplicates kept on one side of the split.
- **The test set is only for reporting.** The model, calibration temperature and review threshold are all chosen on validation data.
- **Uncertainty is part of the output.** Confidence is temperature-scaled on validation data, and photos below the threshold go to a person. Accuracy is reported with a 95% bootstrap interval.
- **Heatmaps are exact.** The logits are the average of the class activation maps, so the overlay shows what the decision was made from.
- **Photo quality is tested.** The test set is re-scored blurred, dark, overexposed, low-contrast and heavily compressed.

## Limits

- Energy and rupee figures are planning estimates from assumed loss ranges per fault (`helioscan/impact.py`), not measurements.
- It reads ordinary photos. It cannot see hotspots, which need a thermal camera.
- It suggests a priority. It does not replace an electrical inspection.

## Earlier version

`solar_fault_detection.ipynb` is the original VGG16 experiment. Its recorded validation accuracy is 84.1%, on a random split that was not checked for duplicates.

## Tests

```bash
.venv/bin/python -m pytest
```

Needs the packages in `requirements-train.txt`.
