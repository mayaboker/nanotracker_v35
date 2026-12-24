"""Tests for interactive selection and the tracked export boundary."""

from pathlib import Path
import runpy
from threading import Event

import cv2
import numpy as np

PLAYER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "track_video.py"


def test_selection_maps_reversed_drag_and_clips_to_preview():
    player = runpy.run_path(str(PLAYER_PATH))
    assert player["selection_box"](
        (410, 260), (90, 100), (100, 50, 400, 200), (800, 400)
    ) == (0, 100, 620, 300)


def test_export_starts_at_seed_and_updates_on_next_frame(tmp_path, monkeypatch):
    player = runpy.run_path(str(PLAYER_PATH))
    export = player["export_video"]
    source = tmp_path / "source.mp4"
    destination = tmp_path / "tracked.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (240, 48)
    )
    assert writer.isOpened()
    for level in (30, 80, 130, 180):
        writer.write(np.full((48, 240, 3), level, dtype=np.uint8))
    writer.release()

    calls = []

    class Tracker:
        used_estimation = False

        def init(self, frame, bbox):
            calls.append(("init", int(frame[0, 0, 0])))

        def update(self, frame, *, dt):
            from types import SimpleNamespace

            calls.append(("update", int(frame[0, 0, 0])))
            assert dt == 1 / 30
            return SimpleNamespace(
                bbox=(10, 10, 20, 20),
                score=SimpleNamespace(combined_score=0.8),
            )

    monkeypatch.setitem(export.__globals__, "make_tracker", Tracker)
    progress = []
    assert export(source, destination, (2, (10, 10, 20, 20)), Event(), progress.append)
    assert [kind for kind, _ in calls] == ["init", "update"]
    assert abs(calls[0][1] - 130) < 10
    assert abs(calls[1][1] - 180) < 10
    assert progress == [1, 2]

    capture = cv2.VideoCapture(str(destination))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == 30
        for level in (130, 180):
            ok, frame = capture.read()
            assert ok
            assert abs(int(frame[0, 0, 0]) - level) < 15
            assert int(frame[10, 15, 1]) > 200
            assert frame[34:44, :, :].max() > 210
        assert not capture.read()[0]
    finally:
        capture.release()

    cancel = Event()
    cancel.set()
    assert not export(source, destination, (2, (10, 10, 20, 20)), cancel, progress.append)
    assert destination.exists()
