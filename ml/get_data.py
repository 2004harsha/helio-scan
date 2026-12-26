"""Find the training photos, downloading the public dataset only when none are supplied."""

from __future__ import annotations

import shutil
import ssl
import time
import urllib.request
import zipfile
from pathlib import Path

from .data import CLASSES, EXTENSIONS

URL = "https://www.kaggle.com/api/v1/datasets/download/pythonafroz/solar-panel-images"
PAGE = "https://www.kaggle.com/datasets/pythonafroz/solar-panel-images"


def has_photos(folder: Path) -> bool:
    """True when every class folder exists somewhere below `folder`."""
    found = {p.name.lower() for p in folder.rglob("*") if p.is_dir()} if folder.is_dir() else set()
    return all(c.lower() in found for c in CLASSES)


def unpack(archive: Path, target: Path) -> None:
    """Extract photos only, refusing paths that would land outside `target`."""
    base = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            out = (base / info.filename).resolve()
            if info.is_dir() or out.suffix.lower() not in EXTENSIONS or not out.is_relative_to(base):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)


def download(target: Path) -> None:
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    part = target.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=60, context=context) as src, open(part, "wb") as dst:
        size, done, shown = int(src.headers.get("Content-Length") or 0), 0, 0.0
        while chunk := src.read(1 << 20):
            dst.write(chunk)
            done += len(chunk)
            if time.monotonic() - shown > 2:
                shown = time.monotonic()
                print(f"  {done / 1e6:.0f}{f' of {size / 1e6:.0f}' if size else ''} MB", flush=True)
    if size and done != size:
        raise OSError("the download stopped early")
    part.replace(target)


def locate(folder: Path) -> Path:
    """Use photos in `folder`, else a zip in it, else download the dataset into it."""
    if has_photos(folder):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    zips = sorted(folder.glob("*.zip"))
    if not zips:
        print("Downloading the solar panel photos (about 320 MB)", flush=True)
        try:
            download(folder / "solar-panel-images.zip")
        except OSError as e:
            raise SystemExit(f"\nCould not download the photos ({e}).\nDownload the zip in your browser from\n  {PAGE}\n"
                             f"put it in\n  {folder}\nand run training again. Do not unzip it.") from e
        zips = [folder / "solar-panel-images.zip"]
    for archive in zips:
        print(f"Unpacking {archive.name}", flush=True)
        try:
            unpack(archive, folder)
        except zipfile.BadZipFile:
            raise SystemExit(f"{archive} is damaged. Delete it and run training again.") from None
    if not has_photos(folder):
        raise SystemExit(f"No photos found. {folder} needs one folder per condition: {', '.join(CLASSES)}")
    return folder
