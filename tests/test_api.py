import csv
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import SIZE, WEIGHTS, picture, stub_program, write_stub_model
from fastapi.testclient import TestClient
from PIL import Image

from helioscan import api, inference
from helioscan.api import ROOT, create_app, csv_safe
from helioscan.impact import CLASSES


def test_inspect_returns_full_record(client, inspect, tmp_path):
    [item] = inspect("red", site=" Roof A ")
    assert item["label"] == item["effective_label"] == "Electrical-damage"
    # Stub logit is 10; with temperature 2 the softmax is e^5 / (e^5 + 5).
    assert item["confidence"] == pytest.approx(np.exp(5) / (np.exp(5) + 5), abs=1e-3)
    assert tuple(item["probabilities"]) == CLASSES
    assert sum(item["probabilities"].values()) == pytest.approx(1)
    assert (item["width"], item["height"], item["site"]) == (80, 40, "Roof A")
    assert item["priority"] == "critical" and item["needs_review"] is False
    # 400 W * 5 h * 30 days = 60 kWh, of which 30-100% is assumed lost, at 8 INR.
    assert item["est_loss_kwh_month"] == [18, 60]
    assert item["est_loss_inr_month"] == [144, 480]
    assert client.get(f"/api/inspections/{item['id']}").json() == item

    photo = client.get(item["image_url"])
    overlay = client.get(item["heatmap_url"])
    assert photo.headers["content-type"] == "image/jpeg"
    assert overlay.headers["content-type"] == "image/png"
    heat = Image.open(io.BytesIO(overlay.content))
    assert heat.mode == "RGBA" and heat.size == Image.open(io.BytesIO(photo.content)).size
    assert (tmp_path / "data" / "app" / "images" / f"{item['id']}.jpg").is_file()


def test_heatmap_highlights_activating_region(client):
    image = Image.new("RGB", (80, 40))
    image.paste("red", (0, 0, 40, 40))
    [item] = client.post("/api/inspect", files={"files": picture(image)}).json()["results"]
    alpha = np.asarray(Image.open(io.BytesIO(client.get(item["heatmap_url"]).content)))[..., 3]
    assert alpha[:, :20].mean() > 150 and alpha[:, 60:].mean() < 10


def test_batch_survives_bad_files(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_FILE_BYTES", 50_000)
    monkeypatch.setattr(inference, "MAX_PIXELS", 1_000_000)
    good = picture("green")
    files = [
        ("files", ("ok.jpg", good)),
        ("files", ("text.jpg", b"not an image")),
        ("files", ("cut.jpg", good[: len(good) // 2])),
        ("files", ("heavy.jpg", b"x" * 50_001)),
        ("files", ("bomb.png", picture("red", (2000, 1000), "PNG"))),
        ("files", ("../../ok.png", picture("blue", fmt="PNG"))),
    ]
    body = client.post("/api/inspect", files=files).json()
    assert [r["label"] for r in body["results"]] == ["Clean", "Snow-Covered"]
    assert body["results"][1]["filename"] == "ok.png"
    errors = {e["filename"]: e["detail"] for e in body["errors"]}
    assert set(errors) == {"text.jpg", "cut.jpg", "heavy.jpg", "bomb.png"}
    assert "MB" in errors["heavy.jpg"] and "megapixels" in errors["bomb.png"]
    assert client.get("/api/inspections").json()["total"] == 2


def test_file_count_limits(client):
    assert client.post("/api/inspect").status_code == 422
    files = [("files", ("a.jpg", b"x"))] * 51
    assert client.post("/api/inspect", files=files).status_code == 422


def test_exif_orientation_is_applied(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to view
    image = Image.new("RGB", (80, 40), "red")
    data = picture(image, exif=exif)
    [item] = client.post("/api/inspect", files={"files": data}).json()["results"]
    assert (item["width"], item["height"]) == (40, 80)
    stored = Image.open(io.BytesIO(client.get(item["image_url"]).content))
    assert stored.size == (40, 80) and not stored.getexif()


def test_large_image_is_stored_downscaled(client):
    data = picture("red", (3200, 1600))
    [item] = client.post("/api/inspect", files={"files": data}).json()["results"]
    assert (item["width"], item["height"]) == (3200, 1600)
    assert Image.open(io.BytesIO(client.get(item["image_url"]).content)).size == (1600, 800)


def test_correction_drives_label_priority_and_impact(client, inspect):
    [item] = inspect("black")  # uniform probabilities
    assert item["needs_review"] is True
    url = f"/api/inspections/{item['id']}"

    fixed = client.patch(url, json={"corrected_label": "Physical-Damage"}).json()
    assert fixed["label"] == item["label"]
    assert fixed["effective_label"] == fixed["corrected_label"] == "Physical-Damage"
    assert fixed["priority"] == "high" and fixed["est_loss_kwh_month"] == [6, 30]
    assert fixed["needs_review"] is False

    assert client.patch(url, json={"corrected_label": None}).json() == item
    assert client.patch(url, json={"corrected_label": "Alien"}).status_code == 422
    assert client.patch(url, json={}).status_code == 422
    assert client.patch("/api/inspections/nope", json={"corrected_label": None}).status_code == 404


def test_filters_and_paging(client, inspect):
    inspect("red", "green", site="North")
    [dark] = inspect("black", site="South")
    client.patch(f"/api/inspections/{dark['id']}", json={"corrected_label": "Clean"})
    inspect("black", site="South")

    def query(**params):
        body = client.get("/api/inspections", params=params).json()
        return len(body["items"]), body["total"]

    assert query() == (4, 4)
    assert query(limit=1, offset=1) == (1, 4)
    assert query(label="Clean") == (2, 2)  # one predicted, one corrected
    assert query(review="true") == (1, 1)
    assert query(review="false") == (3, 3)
    assert query(site="north") == (2, 2)
    assert query(label="", review="", site="") == (4, 4)
    assert query(site="' OR 1=1 --") == (0, 0)
    assert client.get("/api/inspections?label=Alien").status_code == 422


def test_delete_removes_row_and_files(client, inspect, tmp_path):
    [item] = inspect("red")
    url = f"/api/inspections/{item['id']}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == client.delete(url).status_code == 404
    assert client.get(item["image_url"]).status_code == 404
    assert not list((tmp_path / "data" / "app" / "images").iterdir())


def test_csv_export_neutralises_formulas(client, inspect):
    inspect("red", site="=1+1", name="@cmd.jpg")
    response = client.get("/api/export.csv")
    assert response.headers["content-type"].startswith("text/csv")
    [row] = csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))
    assert row["site"] == "'=1+1" and row["filename"] == "'@cmd.jpg"
    assert row["effective_label"] == "Electrical-damage"
    assert float(row["est_loss_kwh_month_high"]) == 60


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", ""), ("roof", "roof"), (" =1", "' =1"), ("-2", "'-2"), ("\tx", "'\tx"), (-2, -2), (None, None)],
)
def test_csv_safe(value, expected):
    assert csv_safe(value) == expected


def test_settings_recompute_existing_impact(client, inspect):
    [item] = inspect("red")
    assert client.get("/api/settings").json() == {"panel_watts": 400, "sun_hours": 5, "tariff_inr": 8}
    new = {"panel_watts": 500, "sun_hours": 4, "tariff_inr": 10}
    assert client.put("/api/settings", json=new).json() == new
    updated = client.get(f"/api/inspections/{item['id']}").json()
    assert updated["est_loss_kwh_month"] == [18, 60]
    assert updated["est_loss_inr_month"] == [180, 600]
    assert client.put("/api/settings", json=new | {"sun_hours": 25}).status_code == 422


def test_summary(client, inspect):
    empty = client.get("/api/summary").json()
    assert empty["total"] == 0 and empty["est_loss_kwh_month"] == [0, 0]

    inspect("red", "green", "blue", "black")
    body = client.get("/api/summary").json()
    assert (body["total"], body["faults"], body["needs_review"]) == (4, 3, 1)
    assert tuple(body["by_label"]) == CLASSES and sum(body["by_label"].values()) == 4
    assert body["by_priority"] == {"critical": 1, "high": 0, "medium": 2, "low": 0, "none": 1}
    # Electrical 18-60, snow 18-60, bird-drop 3-18.
    assert body["est_loss_kwh_month"] == [39, 138]
    assert len(body["daily"]) == 14
    assert sum(d["total"] for d in body["daily"]) == 4
    assert sum(d["faults"] for d in body["daily"]) == 3


def test_model_is_picked_up_when_it_appears(paths, stub):
    with TestClient(create_app(**paths)) as client:
        assert client.get("/api/health").json() == {
            "status": "ok", "demo": False, "model_loaded": False, "model": None,
        }  # fmt: skip
        response = client.post("/api/inspect", files={"files": picture()})
        assert response.status_code == 503 and "helioscan.pt2" in response.json()["detail"]
        assert client.get("/api/summary").status_code == 200

        write_stub_model(paths["model_dir"])
        model = client.get("/api/health").json()["model"]
        assert model["name"] == "stub" and model["threshold"] == 0.6
        assert client.post("/api/inspect", files={"files": picture()}).status_code == 200


def test_corrupt_model_reports_503(paths):
    write_stub_model(paths["model_dir"])
    (paths["model_dir"] / "helioscan.pt2").write_bytes(b"broken")
    with TestClient(create_app(**paths)) as client:
        assert client.post("/api/inspect", files={"files": picture()}).status_code == 503


def test_metrics(client, paths):
    assert client.get("/api/metrics").status_code == 404
    paths["metrics_path"].write_text('{"final": {"accuracy": NaN}}')
    assert client.get("/api/metrics").json() == {"final": {"accuracy": None}}


def test_web_is_served_when_present(paths):
    with TestClient(create_app(**paths)) as client:
        assert client.get("/").status_code == 404
    paths["web_dir"].mkdir()
    (paths["web_dir"] / "index.html").write_text("<h1>hi</h1>")
    with TestClient(create_app(**paths)) as client:
        assert "hi" in client.get("/").text
        assert client.get("/api/health").status_code == 200


def test_preprocess_normalises_in_channel_order(paths, stub):
    write_stub_model(paths["model_dir"])
    card_path = paths["model_dir"] / "model_card.json"
    card = json.loads(card_path.read_text()) | {"mean": [0.5, 0.25, 0], "std": [0.5, 0.25, 2]}
    card_path.write_text(json.dumps(card))
    tensor = inference.Predictor(paths["model_dir"]).preprocess(Image.new("RGB", (9, 5), (255, 0, 255)))
    assert tensor.shape == (1, 3, 32, 32) and tensor.dtype == np.float32
    assert tensor[0, :, 0, 0] == pytest.approx([1, -1, 0.5])


@pytest.fixture
def demo_dir(paths):
    images = paths["demo_dir"] / "images"
    images.mkdir(parents=True)
    (images / "roof.jpg").write_bytes(picture("gray"))
    entry = {
        "label": "Dusty", "site": "Pune", "confidence": 0.7, "needs_review": False,
        "probabilities": {c: 0.7 if c == "Dusty" else 0.06 for c in CLASSES},
    }  # fmt: skip
    seed = [entry | {"file": "roof.jpg", "days_ago": 2}, entry | {"file": "gone.jpg", "days_ago": 1}]
    (paths["demo_dir"] / "seed.json").write_text(json.dumps(seed), encoding="utf-8")


def test_demo_is_seeded_once_and_kept_separate(paths, demo_dir):
    with TestClient(create_app(**paths, demo=True)) as client:
        assert client.get("/api/health").json()["demo"] is True
        [item] = client.get("/api/inspections").json()["items"]  # the missing image is skipped
        assert item["label"] == "Dusty" and item["priority"] == "low"
        assert item["heatmap_url"] is None and item["latency_ms"] is None
        assert client.get(item["image_url"]).status_code == 200
        assert client.get(f"/api/inspections/{item['id']}/heatmap").status_code == 404
        assert [d["total"] for d in client.get("/api/summary").json()["daily"]][-3:] == [1, 0, 0]
        text = client.get("/api/export.csv").content.decode("utf-8-sig")
        assert text.startswith("data_source,") and text.splitlines()[1].startswith("demo,")
        # Uploads never get a made-up prediction.
        assert client.post("/api/inspect", files={"files": picture()}).status_code == 503
        client.delete(f"/api/inspections/{item['id']}")
    with TestClient(create_app(**paths, demo=True)) as client:
        assert client.get("/api/summary").json()["total"] == 0
    with TestClient(create_app(**paths)) as client:
        assert client.get("/api/summary").json()["total"] == 0


def test_demo_without_seed_files_starts_empty(paths):
    with TestClient(create_app(**paths, demo=True)) as client:
        assert client.get("/api/summary").json()["total"] == 0


def test_app_does_not_need_torch_without_a_model(paths):
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from pathlib import Path; from fastapi.testclient import TestClient\n"
        "from helioscan.api import create_app\n"
        "with TestClient(create_app(model_dir=Path('absent'))) as c:\n"
        "    assert c.get('/api/health').json()['model_loaded'] is False"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ), check=True)


def test_exported_torch_program_matches_stub(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("filelock")  # torch.export needs it

    class Net(torch.nn.Module):
        def forward(self, image):
            weights = torch.from_numpy(WEIGHTS)[:, :, None, None]
            cam = torch.nn.functional.avg_pool2d(torch.nn.functional.conv2d(image, weights), SIZE // 4)
            return cam.mean(dim=(2, 3)), cam

    path = tmp_path / "helioscan.pt2"
    torch.export.save(torch.export.export(Net().eval(), (torch.zeros(1, 3, SIZE, SIZE),)), str(path))
    pixels = np.random.default_rng(0).random((1, 3, SIZE, SIZE), np.float32)
    for actual, expected in zip(inference.load_program(path)(pixels), stub_program(path)(pixels)):
        np.testing.assert_allclose(actual, expected, rtol=1e-4)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"])
def test_supported_formats_decode(fmt):
    options = {"save_all": True, "append_images": [Image.new("RGB", (80, 40))]} if fmt == "MPO" else {}
    assert inference.decode_image(picture("red", fmt=fmt, **options)).size == (80, 40)
