"""Videofiler (mp4/mov/mkv ...) ska gå att ladda upp: ljudet plockas ut med
ffmpeg före analys och separering. Förr nekades .mp4 med
"Unsupported file type: .mp4" (Dennis 2026-11-26)."""
from __future__ import annotations

import shutil
import subprocess
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core.registry import _jobs, _readers, _sweeping

FFMPEG = shutil.which("ffmpeg")


@pytest.fixture(autouse=True)
def _isolate_registry():
    _jobs.clear(); _readers.clear(); _sweeping.clear()
    yield
    _jobs.clear(); _readers.clear(); _sweeping.clear()


@pytest.fixture
def client_upload(tmp_path):
    async def _noop_pipeline(job, source_path, jobs_dir):
        return None

    with (
        patch("app.api.jobs.run_pipeline_from_file", _noop_pipeline),
        patch("app.api.jobs.JOBS_DIR", tmp_path),
    ):
        from app.main import app

        with TestClient(app) as c:
            yield c


@pytest.mark.parametrize("name", ["Human Nature.mp4", "klipp.MOV", "a.mkv", "a.m4v"])
def test_upload_accepts_video(client_upload, name):
    r = client_upload.post("/api/jobs/upload", files={"file": (name, b"\x00" * 64, "video/mp4")})
    assert r.status_code == 200, r.text


def test_upload_still_rejects_unknown_type(client_upload):
    r = client_upload.post("/api/jobs/upload", files={"file": ("a.exe", b"\x00", "application/octet-stream")})
    assert r.status_code == 422


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg saknas")
def test_extract_audio_from_video(tmp_path):
    from app.pipeline.runner import _extract_audio_if_video, _validate_audio

    src = tmp_path / "source.mp4"
    subprocess.run(
        [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-shortest", "-c:v", "libx264", "-c:a", "aac", str(src)],
        check=True,
    )
    out = _extract_audio_if_video(src, tmp_path)
    assert out.suffix == ".wav" and out.name.startswith("source")
    assert not src.exists()  # videon tas bort, bara ljudet ligger kvar
    assert 1.5 < _validate_audio(out) < 2.5
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                            "-show_entries", "stream=index", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True)
    assert probe.stdout.strip() == ""


def test_audio_file_passes_through(tmp_path):
    from app.pipeline.runner import _extract_audio_if_video

    src = tmp_path / "source.mp3"
    src.write_bytes(b"x")
    assert _extract_audio_if_video(src, tmp_path) == src
