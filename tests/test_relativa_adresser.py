"""Appen serveras under /music-remixer/ i Toolbox (2026-12-04). En absolut adress
("/api/...", "/js/...") hamnar då hos portalen i stället för hos appen, och
appen gick inte att använda utifrån (App Proxy). Allt ska vara relativt."""
import json
import re
from pathlib import Path

from app.core import persistence
from app.core.models import stem_url

STATIC = Path(__file__).resolve().parent.parent / "static"
ABSOLUT = re.compile(r"""(?:href|src)="/(?!/)|[`"']/(?:api|js|css|vendor)/""")


def test_webbkoden_har_inga_absoluta_adresser():
    filer = [STATIC / "index.html", *sorted((STATIC / "js").glob("*.js")), *sorted((STATIC / "css").glob("*.css"))]
    traffar = [f"{f.name}:{n}: {rad.strip()}" for f in filer
               for n, rad in enumerate(f.read_text().splitlines(), 1) if ABSOLUT.search(rad)]
    assert traffar == []


def test_stem_url_ar_relativ():
    assert stem_url("abc", "vocals") == "api/jobs/abc/stems/vocals.wav"


def test_gammalt_sparat_jobb_far_relativ_adress(tmp_path, monkeypatch):
    jobb = tmp_path / "abc123"
    (jobb / "stems").mkdir(parents=True)
    (jobb / "metadata.json").write_text(json.dumps({
        "job_id": "abc123", "status": "done",
        "stems": [{"name": "vocals", "url": "/api/jobs/abc123/stems/vocals.wav"}],
    }))
    registrerade = []
    monkeypatch.setattr(persistence, "JOBS_DIR", tmp_path)
    monkeypatch.setattr("app.core.registry.register", registrerade.append)
    persistence.load_all_jobs()
    assert registrerade and registrerade[0].stems[0]["url"] == "api/jobs/abc123/stems/vocals.wav"
