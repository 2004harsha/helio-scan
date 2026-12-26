# Run it on another computer

The model is already trained and is inside this folder, so there is no training to do.

**You need:** internet for the first start, and about 3 GB of free space.

## Windows

1. Copy the whole `solar-panel-fault-detection` folder to the computer.
2. Open the folder and double-click `run.bat`.
3. Wait. The first start installs Python if it's missing, then the app's packages (PyTorch alone is about 130 MB).

If Windows shows a "protected your PC" message, click **More info**, then **Run anyway**.

## Mac or Linux

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer.
2. Copy the folder, open a terminal in it and run `sh run.sh`.

## What you should see

- The app opens in your browser at <http://127.0.0.1:8000>.
- The Upload page has no "train the app" message and no "Demo data" bar.
- Upload a panel photo and you get a label, a confidence and a heatmap. It also appears in **Fleet**.

Next time, just start `run.bat` or `sh run.sh` again. This runs the app on that computer only, not on the internet.

---

# Train it again (optional)

Only do this to use different photos or try for better accuracy. It replaces the model in `models/`.
To use your own photos, put them in a folder called `dataset` inside the project, as a zip or as one folder per condition.
Without that, it downloads the public dataset.

- **Windows:** double-click `train.bat`
- **Mac, Linux:** open a terminal in the folder and run `sh train.sh`

Keep the window open and the computer awake. It does everything itself: installs packages, downloads the photos, trains and saves the model.

You need Python 3.10 or newer for this. A graphics card makes it much faster.

**You should see,** in this order:

1. `Step 1 of 2: installing the training packages`
2. `Downloading the solar panel photos`
3. `Training ... on cuda`, `mps` or `cpu`
4. Lines like `resnet18  epoch  1/20  loss ...`
5. `Best: ... Test accuracy ...` and then `Done.`

**Check:** these three files now exist:

- `models/helioscan.pt2`
- `models/model_card.json`
- `reports/metrics.json`

Then close the app and start it again. To update the online version too, see [DEPLOY.md](DEPLOY.md).

---

## If something goes wrong

| Problem | Fix |
|---|---|
| Python not found | Reinstall Python and tick "Add Python to PATH" |
| `No matching distribution found for torch` | Your Python is too new. Install the previous version, delete the `.venv` folder, train again |
| Photo download fails | Download the zip from [Kaggle](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images), put it in a folder called `dataset` inside the project, don't unzip it, train again |
| `out of memory` | Run `train.bat --batch 8` or `sh train.sh --batch 8` |
| `Skipping resnet18` or `Skipping convnext` | The reason is on the same line. Usually the weights didn't download, so check the internet and train again |
| App still says it needs training | Check the three files above exist, close the app, start it again |
| Port 8000 is already in use | Run `run.bat --port 8001` or `sh run.sh --port 8001`, and open that port instead |

---

## For an AI agent

The model is already trained. Run these from the project folder to start the app. Don't use the `.bat` files, because they wait for a key press. Don't change the code unless a step fails.

**Mac, Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-model.txt
.venv/bin/python -m helioscan --no-browser
```

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.venv\Scripts\python.exe -m helioscan --no-browser
```

The last command keeps running because it is the app.

**It worked if both are true:**

1. <http://127.0.0.1:8000/api/health> shows `"model_loaded": true` and `"demo": false`.
2. Uploading a panel photo returns a label, a confidence and a heatmap.

To run the tests or train again, install `requirements-train.txt` instead, then use `python -m pytest -q` or `python -m ml.train`. Training replaces the model, so keep a copy of `models/` and `reports/` first. The app, model and training code were tested on a Mac. `run.bat`, `train.bat`, `run.sh` and `train.sh` have not been run, so if one fails, use the commands above.
