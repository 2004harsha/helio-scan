"""SQLite and file storage for inspections and settings."""

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from .inference import ImageError, Prediction, decode_image, render_heatmap

log = logging.getLogger(__name__)

MAX_SIDE = 1600
DEFAULT_SETTINGS = {"panel_watts": 400.0, "sun_hours": 5.0, "tariff_inr": 8.0}

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,  -- 'model' or 'demo' (illustrative, no heatmap or latency)
    filename TEXT NOT NULL,
    site TEXT NOT NULL,
    created_at TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,
    low_confidence INTEGER NOT NULL,
    corrected_label TEXT,
    latency_ms REAL
);
CREATE INDEX IF NOT EXISTS inspections_created ON inspections (created_at);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value REAL NOT NULL);
"""

EFFECTIVE = "COALESCE(corrected_label, label)"
# A human decision (a correction or a confirmation) resolves the review flag.
NEEDS_REVIEW = "(low_confidence AND corrected_label IS NULL)"
SELECT = f"SELECT *, {EFFECTIVE} AS effective_label, {NEEDS_REVIEW} AS needs_review FROM inspections"
NEWEST_FIRST = "ORDER BY created_at DESC, rowid DESC"


def _to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    del item["low_confidence"]
    item["probabilities"] = json.loads(item["probabilities"])
    item["needs_review"] = bool(item["needs_review"])
    return item


class Store:
    def __init__(self, root: Path):
        self.db_path = root / "helioscan.db"
        self.images = root / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    def image_path(self, inspection_id: str) -> Path:
        return self.images / f"{inspection_id}.jpg"

    def heatmap_path(self, inspection_id: str) -> Path:
        return self.images / f"{inspection_id}.png"

    def _remove_files(self, inspection_id: str) -> None:
        for path in (self.image_path(inspection_id), self.heatmap_path(inspection_id)):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:  # Windows refuses while the file is being served
                log.warning("Could not remove %s: %s", path, exc)

    def _save(
        self,
        db: sqlite3.Connection,
        image: Image.Image,
        *,
        cam: np.ndarray | None = None,
        created_at: datetime | None = None,
        **fields,
    ) -> str:
        """Write the photo, optional heatmap and row. Removes the files if anything fails."""
        inspection_id = uuid4().hex
        stored = image.copy()
        stored.thumbnail((MAX_SIDE, MAX_SIDE))
        row = {
            "id": inspection_id,
            "created_at": (created_at or datetime.now(timezone.utc)).isoformat(timespec="milliseconds"),
            "width": image.width,
            "height": image.height,
            **fields,
            "probabilities": json.dumps(fields["probabilities"]),
        }
        try:
            # Re-encoding drops metadata such as GPS position.
            stored.save(self.image_path(inspection_id), "JPEG", quality=88)
            if cam is not None:
                self.heatmap_path(inspection_id).write_bytes(render_heatmap(cam, stored.size))
            db.execute(
                f"INSERT INTO inspections ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                list(row.values()),
            )
        except BaseException:
            self._remove_files(inspection_id)
            raise
        return inspection_id

    def add(self, image: Image.Image, prediction: Prediction, filename: str, site: str) -> dict:
        with self._connect() as db:
            inspection_id = self._save(
                db,
                image,
                cam=prediction.cam,
                source="model",
                filename=filename,
                site=site,
                label=prediction.label,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                low_confidence=prediction.needs_review,
                latency_ms=prediction.latency_ms,
            )
        return self.get(inspection_id)

    def seed_demo(self, demo_dir: Path) -> None:
        """Load the illustrative demo records once. They are not model output."""
        seed_file = demo_dir / "seed.json"
        if not seed_file.is_file():
            return
        now = datetime.now(timezone.utc)
        with self._connect() as db:
            if db.execute("PRAGMA user_version").fetchone()[0]:
                return
            for entry in json.loads(seed_file.read_text(encoding="utf-8")):
                try:
                    image = decode_image((demo_dir / "images" / entry["file"]).read_bytes())
                except (OSError, ImageError) as exc:
                    log.warning("Skipping demo image %s: %s", entry["file"], exc)
                    continue
                self._save(
                    db,
                    image,
                    created_at=now - timedelta(days=entry["days_ago"]),
                    source="demo",
                    filename=Path(entry["file"]).name,
                    site=entry["site"],
                    label=entry["label"],
                    confidence=entry["confidence"],
                    probabilities=entry["probabilities"],
                    low_confidence=entry["needs_review"],
                )
            db.execute("PRAGMA user_version = 1")

    def get(self, inspection_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(f"{SELECT} WHERE id = ?", (inspection_id,)).fetchone()
        return _to_dict(row) if row else None

    def find(
        self,
        limit: int = -1,
        offset: int = 0,
        label: str | None = None,
        review: bool | None = None,
        site: str | None = None,
    ) -> tuple[list[dict], int]:
        """Newest first. A limit of -1 returns every match."""
        clauses, params = ["1"], []
        for clause, value in (
            (f"{EFFECTIVE} = ?", label),
            (f"{NEEDS_REVIEW} = ?", review),
            ("site = ? COLLATE NOCASE", site),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        where = "WHERE " + " AND ".join(clauses)
        with self._connect() as db:
            total = db.execute(f"SELECT COUNT(*) FROM inspections {where}", params).fetchone()[0]
            rows = db.execute(
                f"{SELECT} {where} {NEWEST_FIRST} LIMIT ? OFFSET ?", [*params, limit, offset]
            ).fetchall()
        return [_to_dict(row) for row in rows], total

    def correct(self, inspection_id: str, label: str | None) -> dict | None:
        with self._connect() as db:
            db.execute(
                "UPDATE inspections SET corrected_label = ? WHERE id = ?", (label, inspection_id)
            )
        return self.get(inspection_id)

    def delete(self, inspection_id: str) -> bool:
        with self._connect() as db:
            deleted = db.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,)).rowcount
        if deleted:
            self._remove_files(inspection_id)
        return bool(deleted)

    def counts(self, days: int = 14) -> dict:
        """Counts per effective label, open reviews, and a gap-free daily series (local dates)."""
        today = date.today()
        dates = [(today - timedelta(days=n)).isoformat() for n in reversed(range(days))]
        with self._connect() as db:
            by_label = dict(
                db.execute(f"SELECT {EFFECTIVE}, COUNT(*) FROM inspections GROUP BY 1").fetchall()
            )
            review = db.execute(f"SELECT COUNT(*) FROM inspections WHERE {NEEDS_REVIEW}").fetchone()[0]
            daily = {
                day: (total, faults)
                for day, total, faults in db.execute(
                    f"SELECT date(created_at, 'localtime') AS day, COUNT(*), SUM({EFFECTIVE} != 'Clean')"
                    " FROM inspections GROUP BY day HAVING day >= ?",
                    (dates[0],),
                )
            }
        series = [
            {"date": day, "total": total, "faults": faults}
            for day in dates
            for total, faults in [daily.get(day, (0, 0))]
        ]
        return {"by_label": by_label, "needs_review": review, "daily": series}

    def settings(self) -> dict:
        with self._connect() as db:
            return DEFAULT_SETTINGS | dict(db.execute("SELECT key, value FROM settings").fetchall())

    def save_settings(self, values: dict) -> dict:
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO settings VALUES (?, ?)", values.items())
        return self.settings()
