import io
import json
import os
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models.file import FileRecord
from app.models.resume import Resume

client = TestClient(app)


def _get_auth_headers():
    email = "deploy_check_student@example.com"
    password = "Password123!"
    client.post("/auth/register", json={
        "name": "Deploy Checker",
        "email": email,
        "password": password,
    })
    res = client.post(
        "/auth/login",
        data={"username": email, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _make_sample_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 750, "Alex Deploy Student - Backend Engineer Intern")
    c.drawString(72, 730, "Skills: Python, FastAPI, PostgreSQL, Docker, React, SQL")
    c.drawString(72, 710, "Experience: Built REST APIs and microservices.")
    c.save()
    return buf.getvalue()


def test_health_and_cors_configuration():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json().get("status") == "healthy"

    origins = settings.get_cors_origins()
    assert "*" not in origins
    assert settings.FRONTEND_URL.rstrip("/") in origins


def test_persistent_resume_and_file_storage_survives_disk_loss():
    headers = _get_auth_headers()
    pdf_bytes = _make_sample_pdf_bytes()

    # 1. Upload resume with unsafe path characters in filename
    up_res = client.post(
        "/resumes/upload",
        files={"file": ("../../unsafe resume?.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up_res.status_code == 200, up_res.text
    resume_id = up_res.json()["id"]

    # Check DB persistence & filename safety
    db = SessionLocal()
    try:
        resume_row = db.query(Resume).filter(Resume.id == resume_id).first()
        assert resume_row is not None
        assert resume_row.file_content == pdf_bytes
        assert ".." not in os.path.basename(resume_row.file_path)
        assert "?" not in os.path.basename(resume_row.file_path)

        # Simulate ephemeral container restart wiping disk file
        if resume_row.file_path and os.path.exists(resume_row.file_path):
            os.remove(resume_row.file_path)
        assert not os.path.exists(resume_row.file_path)
    finally:
        db.close()

    # Download MUST still succeed directly from DB file_content
    dl_res = client.get(f"/resumes/{resume_id}/download", headers=headers)
    assert dl_res.status_code == 200
    assert dl_res.content == pdf_bytes

    # 2. Upload generic user file and verify DB fallback download
    txt_bytes = b"Persistent portfolio note for Render deployment"
    file_up = client.post(
        "/files/upload",
        files={"file": ("../notes.txt", txt_bytes, "text/plain")},
        headers=headers,
    )
    assert file_up.status_code == 200, file_up.text
    file_id = file_up.json()["id"]

    db = SessionLocal()
    try:
        file_row = db.query(FileRecord).filter(FileRecord.id == file_id).first()
        assert file_row is not None
        assert file_row.file_content == txt_bytes
        if file_row.file_path and os.path.exists(file_row.file_path):
            os.remove(file_row.file_path)
    finally:
        db.close()

    file_dl = client.get(f"/files/{file_id}/download", headers=headers)
    assert file_dl.status_code == 200
    assert file_dl.content == txt_bytes


def test_oversized_upload_rejected():
    headers = _get_auth_headers()
    too_large = b"a" * ((settings.MAX_UPLOAD_MB + 1) * 1024 * 1024)
    res = client.post(
        "/files/upload",
        files={"file": ("big.txt", too_large, "text/plain")},
        headers=headers,
    )
    assert res.status_code == 413


def test_render_and_vercel_configs_valid_and_secret_free():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    render_path = os.path.join(repo_root, "render.yaml")
    vercel_path = os.path.join(repo_root, "frontend", "vercel.json")
    backend_env_ex = os.path.join(repo_root, "backend", ".env.example")
    frontend_env_ex = os.path.join(repo_root, "frontend", ".env.example")

    assert os.path.exists(render_path)
    assert os.path.exists(vercel_path)
    assert os.path.exists(backend_env_ex)
    assert os.path.exists(frontend_env_ex)

    with open(render_path, encoding="utf-8") as f:
        render_cfg = yaml.safe_load(f)
    assert "databases" in render_cfg and "services" in render_cfg
    assert render_cfg["services"][0]["rootDir"] == "backend"
    assert render_cfg["services"][0]["healthCheckPath"] == "/health"

    with open(vercel_path, encoding="utf-8") as f:
        vercel_cfg = json.load(f)
    assert vercel_cfg["buildCommand"] == "npm run build"
    assert vercel_cfg["outputDirectory"] == "dist"
    assert vercel_cfg["rewrites"][0]["destination"] == "/index.html"

    for p in (render_path, vercel_path, backend_env_ex, frontend_env_ex):
        with open(p, encoding="utf-8") as f:
            raw = f.read()
        assert "gsk_" not in raw, f"Possible Groq API key leak in {p}"
        assert "InfosysAIInternship" not in raw, f"Dev SECRET_KEY leak in {p}"


def test_postgresql_sqlalchemy_driver_resolves():
    """Verify Render postgresql:// URL resolves cleanly with psycopg driver."""
    from sqlalchemy import create_engine
    import psycopg

    assert hasattr(psycopg, "__version__")
    pg_engine = create_engine("postgresql://user:pass@localhost:5432/career_companion")
    assert pg_engine.dialect.name == "postgresql"
    assert pg_engine.dialect.driver == "psycopg"

    req_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "requirements.txt")
    )
    with open(req_path, encoding="utf-8") as f:
        reqs = f.read().lower()
    assert "psycopg[binary]" in reqs
