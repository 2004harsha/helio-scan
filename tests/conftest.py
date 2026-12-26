import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from helioscan import inference
from helioscan.api import create_app
from helioscan.impact import CLASSES

SIZE = 32


WEIGHTS = np.zeros((6, 3), np.float32)
for _label, _channel in (("Electrical-damage", 0), ("Clean", 1), ("Snow-Covered", 2)):
    WEIGHTS[CLASSES.index(_label), _channel] = 10


def stub_program(path):
    """Numpy stand-in for the exported network, so most tests run without PyTorch.

    Red -> Electrical-damage, green -> Clean, blue -> Snow-Covered, black -> uniform.
    """

    def run(pixels):
        cam = np.einsum("lc,chw->lhw", WEIGHTS, pixels[0])
        cam = cam.reshape(6, 4, SIZE // 4, 4, SIZE // 4).mean(axis=(2, 4))
        return cam.mean(axis=(1, 2)), cam

    return run


def write_stub_model(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "helioscan.pt2").touch()
    card = {
        "name": "stub", "version": "0", "classes": list(CLASSES), "input_size": SIZE,
        "resize_mode": "squash", "mean": [0, 0, 0], "std": [1, 1, 1],
        "temperature": 2.0, "confidence_threshold": 0.6,
    }  # fmt: skip
    (path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")


def picture(color="red", size=(80, 40), fmt="JPEG", **save):
    out = io.BytesIO()
    image = color if isinstance(color, Image.Image) else Image.new("RGB", size, color)
    image.save(out, fmt, **save)
    return out.getvalue()


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HELIOSCAN_DATA", str(tmp_path / "data"))
    return {
        "model_dir": tmp_path / "models",
        "metrics_path": tmp_path / "metrics.json",
        "web_dir": tmp_path / "web",
        "demo_dir": tmp_path / "demo",
    }


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(inference, "load_program", stub_program)


@pytest.fixture
def client(paths, stub):
    write_stub_model(paths["model_dir"])
    with TestClient(create_app(**paths)) as test_client:
        yield test_client


@pytest.fixture
def inspect(client):
    def run(*colors, site="", name="panel.jpg"):
        files = [("files", (name, picture(c), "image/jpeg")) for c in colors]
        response = client.post("/api/inspect", files=files, data={"site": site})
        assert response.status_code == 200, response.text
        return response.json()["results"]

    return run
