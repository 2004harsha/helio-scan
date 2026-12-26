"""HTTP API. Serves the web app at /.

Endpoints are plain `def` on purpose: FastAPI runs them in a worker thread, so
image decoding, inference and SQLite never block the event loop.
"""

import csv
import io
import json
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .impact import CLASSES, FAULTS, PRIORITIES, assess, estimate_loss
from .inference import ImageError, ModelLoader, ModelUnavailable, decode_image
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MAX_FILES = 50
MAX_FILE_BYTES = 20 * 1024 * 1024

# Windows can map these to text/plain in the registry, which breaks the web app.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

Label = Literal[CLASSES]

CSV_COLUMNS = (
    "data_source", "id", "created_at", "filename", "site", "effective_label", "label", "corrected_label",
    "confidence", "needs_review", "priority", "action",
)  # fmt: skip
CSV_RANGES = {
    "loss_pct_range": "assumed_loss_pct",
    "est_loss_kwh_month": "est_loss_kwh_month",
    "est_loss_inr_month": "est_loss_inr_month",
}


class Correction(BaseModel):
    corrected_label: Label | None


class Settings(BaseModel):
    panel_watts: float = Field(gt=0, le=2000, allow_inf_nan=False)
    sun_hours: float = Field(gt=0, le=24, allow_inf_nan=False)
    tariff_inr: float = Field(ge=0, le=1000, allow_inf_nan=False)


def present(item: dict, settings: dict) -> dict:
    """Stored record -> API Inspection, with impact from the current settings."""
    base = f"/api/inspections/{item['id']}"
    return {
        **item,
        **assess(item["effective_label"], settings),
        "image_url": f"{base}/image",
        "heatmap_url": f"{base}/heatmap" if item["source"] == "model" else None,
    }


def csv_safe(value):
    """Stop spreadsheets from running user-supplied text as a formula."""
    if isinstance(value, str) and (value[:1] in "\t\r\n" or value.lstrip()[:1] in "=+-@"):
        return f"'{value}" if value else value
    return value


def create_app(
    data_dir: Path | None = None,
    model_dir: Path = MODEL_DIR,
    metrics_path: Path = ROOT / "reports" / "metrics.json",
    web_dir: Path = ROOT / "web",
    demo_dir: Path = ROOT / "demo",
    demo: bool = False,
) -> FastAPI:
    models = ModelLoader(model_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        root = Path(data_dir or os.environ.get("HELIOSCAN_DATA") or ROOT / "data")
        app.state.store = Store(root / ("demo" if demo else "app"))
        if demo:
            app.state.store.seed_demo(demo_dir)
        yield

    app = FastAPI(title="HelioScan", version=__version__, lifespan=lifespan)
    app.state.models = models

    def store() -> Store:
        return app.state.store

    def found(item: dict | None) -> dict:
        if item is None:
            raise HTTPException(404, "Inspection not found.")
        return item

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable(_: Request, exc: ModelUnavailable):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.get("/api/health")
    def health():
        try:
            model = models.get().info()
        except ModelUnavailable:
            model = None
        return {"status": "ok", "demo": demo, "model_loaded": model is not None, "model": model}

    @app.post("/api/inspect")
    def inspect(
        files: Annotated[list[UploadFile], File()],
        site: Annotated[str, Form(max_length=120)] = "",
    ):
        if len(files) > MAX_FILES:
            raise HTTPException(422, f"Upload at most {MAX_FILES} images at a time.")
        predictor = models.get()
        settings = store().settings()
        results, errors = [], []
        for upload in files:
            filename = (upload.filename or "image").replace("\\", "/").rsplit("/", 1)[-1][:255]
            try:
                data = upload.file.read(MAX_FILE_BYTES + 1)
                if len(data) > MAX_FILE_BYTES:
                    raise ImageError(f"File is larger than {MAX_FILE_BYTES // 1024**2} MB.")
                image = decode_image(data)
            except ImageError as exc:
                errors.append({"filename": filename, "detail": str(exc)})
                continue
            item = store().add(image, predictor.predict(image), filename, site.strip())
            results.append(present(item, settings))
        return {"results": results, "errors": errors}

    @app.get("/api/inspections")
    def list_inspections(
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        label: Label | Literal[""] = "",
        review: bool | Literal[""] = "",
        site: str = "",
    ):
        items, total = store().find(
            limit, offset, label or None, None if review == "" else review, site.strip() or None
        )
        settings = store().settings()
        return {"items": [present(item, settings) for item in items], "total": total}

    @app.get("/api/inspections/{inspection_id}")
    def get_inspection(inspection_id: str):
        return present(found(store().get(inspection_id)), store().settings())

    @app.patch("/api/inspections/{inspection_id}")
    def correct_inspection(inspection_id: str, body: Correction):
        item = found(store().correct(inspection_id, body.corrected_label))
        return present(item, store().settings())

    @app.delete("/api/inspections/{inspection_id}", status_code=204)
    def delete_inspection(inspection_id: str):
        if not store().delete(inspection_id):
            raise HTTPException(404, "Inspection not found.")

    def stored_file(path: Path, media_type: str) -> FileResponse:
        if not path.is_file():
            raise HTTPException(404, "Image file not found.")
        return FileResponse(path, media_type=media_type)

    # Paths are built from the stored id, never from the URL.
    @app.get("/api/inspections/{inspection_id}/image")
    def get_image(inspection_id: str):
        item = found(store().get(inspection_id))
        return stored_file(store().image_path(item["id"]), "image/jpeg")

    @app.get("/api/inspections/{inspection_id}/heatmap")
    def get_heatmap(inspection_id: str):
        item = found(store().get(inspection_id))
        return stored_file(store().heatmap_path(item["id"]), "image/png")

    @app.get("/api/summary")
    def summary():
        counts, settings = store().counts(), store().settings()
        by_label = {c: counts["by_label"].get(c, 0) for c in CLASSES}
        by_priority = dict.fromkeys(PRIORITIES, 0)
        for label, n in by_label.items():
            by_priority[FAULTS[label].priority] += n
        losses = [estimate_loss(label, settings, panels=n) for label, n in by_label.items()]
        total = sum(by_label.values())
        return {
            "total": total,
            "faults": total - by_label["Clean"],
            "needs_review": counts["needs_review"],
            "by_label": by_label,
            "by_priority": by_priority,
            **{
                key: [round(sum(loss[key][i] for loss in losses), 2) for i in (0, 1)]
                for key in ("est_loss_kwh_month", "est_loss_inr_month")
            },
            "daily": counts["daily"],
        }

    @app.get("/api/export.csv")
    def export_csv():
        items, _ = store().find()
        settings = store().settings()
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(
            [*CSV_COLUMNS, *(f"{name}_{end}" for name in CSV_RANGES.values() for end in ("low", "high"))]
        )
        for item in items:
            row = {"data_source": item["source"], **present(item, settings)}
            values = [row[c] for c in CSV_COLUMNS] + [v for key in CSV_RANGES for v in row[key]]
            writer.writerow([csv_safe(v) for v in values])
        return Response(
            out.getvalue().encode("utf-8-sig"),  # the BOM makes Excel read UTF-8
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="helioscan-inspections.csv"'},
        )

    @app.get("/api/metrics")
    def metrics():
        try:
            # NaN and Infinity are not valid JSON for browsers.
            return json.loads(metrics_path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        except (OSError, ValueError):
            raise HTTPException(404, "No evaluation report found (reports/metrics.json).") from None

    @app.get("/api/settings")
    def get_settings():
        return store().settings()

    @app.put("/api/settings")
    def put_settings(body: Settings):
        return store().save_settings(body.model_dump())

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
