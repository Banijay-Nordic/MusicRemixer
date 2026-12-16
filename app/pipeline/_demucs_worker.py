"""Subprocess worker: runs a Demucs model on one WAV file and writes the stems
with soundfile.

Replaces `python -m demucs`. The demucs 4.0.1 CLI reads and writes audio
through torchaudio.load()/save(), and since torchaudio 2.9 those need the
separate torchcodec package (ABI-bound to one torch build). Here demucs is
only used for the model itself; audio I/O goes through libsndfile.

Arguments mirror the CLI subset the pipeline used (-n, -d, -o, source) and
the output layout is the same: <out>/<model>/<source stem>/<source>.wav.
Stderr: tqdm progress from apply_model (parsed by separate._read_progress).
Exit code: 0 on success, non-zero on failure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def read_wav(path: Path):
    """Return a float32 tensor shaped (channels, samples) and its sample rate."""
    import torch

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(data.T)), sr


def write_stem(wav, path: Path, samplerate: int) -> None:
    """Write (channels, samples) as 16-bit PCM WAV, scaled down if it would
    clip — the same as the demucs CLI defaults (clip='rescale', int16)."""
    wav = wav.detach().cpu()
    wav = wav / max(1.01 * float(wav.abs().max()), 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.numpy().T, samplerate, subtype="PCM_16")


def separate_file(model_name: str, device: str, out_dir: Path, source: Path) -> Path:
    from demucs.apply import apply_model
    from demucs.audio import convert_audio
    from demucs.pretrained import get_model

    model = get_model(model_name)
    model.cpu()
    model.eval()

    wav, sr = read_wav(source)
    wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)

    # Same normalisation as demucs.separate.main.
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    wav = (wav - mean) / std
    sources = apply_model(
        model,
        wav[None],
        device=device,
        shifts=1,
        split=True,
        overlap=0.25,
        progress=True,
        num_workers=0,
    )[0]
    sources = sources * std + mean

    track_dir = out_dir / model_name / source.stem
    for stem, audio in zip(model.sources, sources, strict=True):
        write_stem(audio, track_dir / f"{stem}.wav", model.samplerate)
    return track_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--name", required=True)
    p.add_argument("-d", "--device", default="cpu")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("source")
    args = p.parse_args()
    separate_file(args.name, args.device, Path(args.out), Path(args.source))


if __name__ == "__main__":
    main()
