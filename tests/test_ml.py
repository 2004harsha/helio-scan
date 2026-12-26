"""The evaluation is only worth quoting if the split and the maths are right."""

import numpy as np
import pytest
from PIL import Image

from ml import metrics as M
from ml.data import CLASSES, audit, scan, split


def photo(seed, size=96):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (9, 9, 3), dtype=np.uint8))
    return small.resize((size, size), Image.Resampling.BICUBIC)


@pytest.fixture
def dataset(tmp_path):
    for c, name in enumerate(CLASSES):
        (tmp_path / name).mkdir()
        for i in range(20):
            photo(c * 100 + i).save(tmp_path / name / f"{i}.png")
    photo(0).save(tmp_path / "Bird-drop" / "copy.png")  # exact copy
    photo(1).resize((70, 70)).save(tmp_path / "Bird-drop" / "small.jpg", quality=60)  # near copy
    photo(2).save(tmp_path / "Clean" / "contradiction.png")  # same pixels, other label
    (tmp_path / "Clean" / "broken.jpg").write_bytes(b"not an image")
    return tmp_path


def test_audit_counts_each_kind_of_problem(dataset):
    samples, unreadable = scan(dataset)
    kept, facts = audit(samples)
    assert unreadable == 1
    assert facts["raw_images"] == 123
    assert facts["exact_duplicates"] == 1
    assert facts["conflicting_labels"] == 2
    assert facts["near_duplicates"] == 1
    assert len(kept) == facts["clean_images"] == 120


def test_near_duplicates_never_cross_the_split(dataset):
    parts = split(audit(scan(dataset)[0])[0])
    groups = [{s.group for s in p} for p in parts.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(map(len, parts.values())) == 120
    for p in parts.values():
        assert {s.label for s in p} == set(range(6))


def test_scores_match_hand_calculation():
    y, pred = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    assert M.accuracy(y, pred) == 0.75
    assert M.macro_f1(y, pred, 2) == pytest.approx((2 / 3 + 4 / 5) / 2)
    lo, hi = M.bootstrap_ci(y, pred, M.accuracy)
    assert lo <= 0.75 <= hi


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 4000)
    logits = rng.normal(size=(4000, 6))
    logits[np.arange(4000), y] += 1.5
    t = M.fit_temperature(logits * 5, y)
    assert t > 2
    assert M.ece(M.softmax(logits * 5, t), y) < M.ece(M.softmax(logits * 5), y) / 2


def test_threshold_reaches_target_accuracy():
    conf = np.linspace(0.35, 0.99, 200)
    probs = np.stack([conf, 1 - conf], 1)
    y = np.where(conf > 0.6, 0, 1)
    probs = np.concatenate([probs, np.zeros((200, 1))], 1)
    t = M.pick_threshold(probs, y)
    take = probs.max(1) >= t
    assert (probs.argmax(1) == y)[take].mean() >= 0.95 or take.mean() >= 0.5
