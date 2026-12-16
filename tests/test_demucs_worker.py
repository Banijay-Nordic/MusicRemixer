"""The Demucs stage must write its stems without torchaudio.save(): since
torchaudio 2.9 that call needs torchcodec, and `python -m demucs` crashed on
the first stem. The worker reads and writes WAV with soundfile instead."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from app.pipeline import _demucs_worker as worker


class _FakeModel:
    """Two-source stand-in for a demucs model: 'a' = input, 'b' = input * -0.5."""

    samplerate = 44100
    audio_channels = 2
    sources = ["a", "b"]

    def cpu(self):
        return self

    def eval(self):
        return self


def _fake_apply_model(model, mix, **kwargs):
    assert kwargs.get("progress") is True
    return torch.stack([mix, mix * -0.5], dim=1)


def test_worker_writes_every_stem_as_pcm16_wav_without_torchaudio(tmp_path, monkeypatch):
    sr = 44100
    t = np.arange(sr) / sr
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1) * 0.5
    src = tmp_path / "instrumental.wav"
    sf.write(str(src), stereo.astype(np.float32), sr, subtype="PCM_16")

    import demucs.apply
    import demucs.pretrained

    monkeypatch.setattr(demucs.pretrained, "get_model", lambda name: _FakeModel())
    monkeypatch.setattr(demucs.apply, "apply_model", _fake_apply_model)
    # Any torchaudio save/load would mean the torchcodec path is back.
    boom = types.SimpleNamespace(
        save=lambda *a, **k: (_ for _ in ()).throw(AssertionError("torchaudio.save called")),
        load=lambda *a, **k: (_ for _ in ()).throw(AssertionError("torchaudio.load called")),
    )
    import torchaudio

    monkeypatch.setattr(torchaudio, "save", boom.save)
    monkeypatch.setattr(torchaudio, "load", boom.load)

    out = worker.separate_file("fake_model", "cpu", tmp_path / "out", src)

    assert out == tmp_path / "out" / "fake_model" / "instrumental"
    for stem in ("a", "b"):
        info = sf.info(str(out / f"{stem}.wav"))
        assert info.samplerate == sr
        assert info.channels == 2
        assert info.frames == sr
        assert info.subtype == "PCM_16"

    a, _ = sf.read(str(out / "a.wav"))
    assert np.allclose(a, stereo, atol=2e-3), "stem 'a' should round-trip the input"


def test_write_stem_rescales_instead_of_clipping(tmp_path):
    loud = torch.tensor([[2.0, -1.0, 0.5], [0.0, 1.5, -2.0]])
    path = tmp_path / "x.wav"
    worker.write_stem(loud, path, 44100)
    data, _ = sf.read(str(path))
    assert np.abs(data).max() < 1.0
    # Shape preserved: peak sample is where the input peak was.
    assert np.argmax(np.abs(data[:, 0])) == 0


def test_pipeline_runs_our_worker_not_the_demucs_cli():
    src = Path(worker.__file__).with_name("separate.py").read_text()
    assert '"-m", "demucs"' not in src
    assert "_demucs_worker.py" in src
