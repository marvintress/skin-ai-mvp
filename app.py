from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from analyzer import MODEL_PATH, IntakeData, analyze_skin
from image_quality import check_image_quality

BASE_DIR = Path(__file__).resolve().parent
TREATMENTS_PATH = BASE_DIR / "treatments.json"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Skin Pre-Consultation AI (Local MVP)")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def load_treatments() -> dict[str, Any]:
    with TREATMENTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Missing static/index.html</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "backends": {
                "demo": True,
                "ollama": True,
                "pytorch_model_ready": MODEL_PATH.exists(),
                "gemini_key_set": bool(
                    os.getenv("GOOGLE_AI_STUDIO_KEY", "").strip()
                    or os.getenv("VERTEX_GEMINI_API_KEY", "").strip()
                    or os.getenv("GEMINI_API_KEY", "").strip()
                ),
                "openai_key_set": bool(os.getenv("OPENAI_API_KEY", "").strip()),
            },
        }
    )


@app.post("/api/analyze")
async def analyze_endpoint(
    photo: UploadFile = File(...),
    backend: str = Form("demo"),
    skin_type: str = Form("combination"),
    primary_concern: str = Form("unsure"),
    sensitivity: str = Form("low"),
    red_flag: bool = Form(False),
    notes: str = Form(""),
) -> JSONResponse:
    raw_bytes = await photo.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        img, quality = check_image_quality(raw_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read image file: {exc}"
        ) from exc

    if not quality.ok:
        return JSONResponse(
            status_code=422,
            content={
                "error": "Photo quality check failed.",
                "quality": {
                    "width": quality.width,
                    "height": quality.height,
                    "brightness": quality.brightness,
                    "sharpness": quality.sharpness,
                    "warnings": quality.warnings,
                    "errors": quality.errors,
                },
            },
        )

    intake = IntakeData(
        skin_type=skin_type,
        primary_concern=primary_concern,
        sensitivity=sensitivity,
        red_flag=red_flag,
        notes=notes.strip(),
    )

    try:
        result = await analyze_skin(img, intake, backend=backend)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    catalog = load_treatments()
    recommended_sections = {}
    if not result.red_flag_triggered:
        for cond in result.detected_conditions:
            if cond in catalog["conditions"]:
                recommended_sections[cond] = {
                    "key": cond,
                    "score": result.scores.get(cond, 0.0),
                    **catalog["conditions"][cond],
                }

    preview = img.copy()
    preview.thumbnail((900, 900))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=90)
    cropped_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return JSONResponse(
        {
            "clinic_name": catalog.get("clinic_name", "Skin Clinic"),
            "disclaimer": catalog.get("disclaimer", ""),
            "backend_used": result.backend_used,
            "cropped_image": f"data:image/jpeg;base64,{cropped_b64}",
            "quality": {
                "width": quality.width,
                "height": quality.height,
                "brightness": quality.brightness,
                "sharpness": quality.sharpness,
                "face_cropped": quality.face_cropped,
                "warnings": quality.warnings,
            },
            "scores": result.scores,
            "detected_conditions": result.detected_conditions,
            "observations": result.observations,
            "regions": [
                {
                    "id": r.id,
                    "condition": r.condition,
                    "label": r.label,
                    "x": r.x,
                    "y": r.y,
                    "w": r.w,
                    "h": r.h,
                    "confidence": r.confidence,
                    "note": r.note,
                }
                for r in result.regions
            ],
            "red_flag_triggered": result.red_flag_triggered,
            "red_flag_reason": result.red_flag_reason,
            "recommendations": recommended_sections,
        }
    )
