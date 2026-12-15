from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

CONDITIONS = ("acne", "hyperpigmentation", "wrinkles")
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "skin_classifier.pt"


@dataclass
class IntakeData:
    skin_type: str = "combination"
    primary_concern: str = "unsure"
    sensitivity: str = "low"
    red_flag: bool = False
    notes: str = ""


@dataclass
class HighlightRegion:
    id: str
    condition: str
    label: str
    x: float  # normalized 0.0 - 1.0 (left)
    y: float  # normalized 0.0 - 1.0 (top)
    w: float  # normalized width
    h: float  # normalized height
    confidence: float
    note: str = ""


@dataclass
class AnalysisResult:
    backend_used: str
    scores: dict[str, float]
    detected_conditions: list[str]
    observations: list[str]
    regions: list[HighlightRegion]
    red_flag_triggered: bool
    red_flag_reason: str = ""
    raw_meta: dict[str, Any] = field(default_factory=dict)


def _image_to_jpeg_b64(img: Image.Image, max_size: int = 1024) -> str:
    copy = img.copy()
    copy.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_vision_prompt(intake: IntakeData) -> str:
    return (
        "You are a cosmetic skincare pre-consultation assistant (NOT a medical doctor). "
        "Analyze the uploaded face selfie for 3 cosmetic skin concerns ONLY: "
        "1) acne (visible blemishes, pimples, clogged pores, localized redness), "
        "2) hyperpigmentation (dark spots, sun spots, post-blemish marks, uneven tone), "
        "3) wrinkles (fine lines, expression lines, creases, loss of firmness).\n\n"
        "Identify up to 5 specific visible areas on the face using normalized coordinates "
        "(x, y, w, h all between 0.0 and 1.0, where x,y is top-left of the box). "
        "Also check for visual red flags (irregular/changing dark mole, open bleeding sore, severe rash).\n\n"
        "Respond ONLY with valid JSON matching this exact schema:\n"
        "{\n"
        '  "scores": {"acne": 0.0, "hyperpigmentation": 0.0, "wrinkles": 0.0},\n'
        '  "regions": [\n'
        '    {"condition": "acne", "label": "Cheek blemishes", "x": 0.25, "y": 0.45, "w": 0.16, "h": 0.14, "confidence": 0.82, "note": "Visible surface congestion and redness"}\n'
        "  ],\n"
        '  "observations": ["short plain-English observation"],\n'
        '  "red_flag": false,\n'
        '  "red_flag_reason": ""\n'
        "}\n"
        "Never use medical diagnosis language."
    )


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def _clamp01(val: Any, default: float = 0.0) -> float:
    try:
        return round(max(0.0, min(1.0, float(val))), 3)
    except (TypeError, ValueError):
        return default


def _parse_regions(raw_regions: Any) -> list[HighlightRegion]:
    regions: list[HighlightRegion] = []
    if not isinstance(raw_regions, list):
        return regions

    for idx, item in enumerate(raw_regions[:6]):
        if not isinstance(item, dict):
            continue
        cond = str(item.get("condition", "")).strip().lower()
        if cond not in CONDITIONS:
            continue
        x = _clamp01(item.get("x"), 0.35)
        y = _clamp01(item.get("y"), 0.35)
        w = max(0.08, min(0.65, _clamp01(item.get("w"), 0.18)))
        h = max(0.08, min(0.65, _clamp01(item.get("h"), 0.14)))
        if x + w > 1.0:
            x = max(0.0, 1.0 - w)
        if y + h > 1.0:
            y = max(0.0, 1.0 - h)

        regions.append(
            HighlightRegion(
                id=f"reg_{idx + 1}",
                condition=cond,
                label=str(item.get("label") or cond.title())[:48],
                x=x,
                y=y,
                w=w,
                h=h,
                confidence=_clamp01(item.get("confidence"), 0.65),
                note=str(item.get("note", ""))[:160],
            )
        )
    return regions


def _default_regions_for_conditions(scores: dict[str, float]) -> list[HighlightRegion]:
    templates = {
        "acne": ("Cheek / T-Zone Congestion", 0.24, 0.44, 0.20, 0.16, "Localized blemishes or clogged pores."),
        "hyperpigmentation": ("Uneven Tone / Sun Spots", 0.56, 0.42, 0.20, 0.16, "Area showing subtle pigment variation."),
        "wrinkles": ("Forehead & Expression Lines", 0.32, 0.20, 0.36, 0.13, "Fine surface lines and expression creasing."),
    }
    out: list[HighlightRegion] = []
    for idx, cond in enumerate(CONDITIONS):
        if scores.get(cond, 0.0) >= 0.35:
            label, x, y, w, h, note = templates[cond]
            out.append(
                HighlightRegion(
                    id=f"reg_{idx + 1}",
                    condition=cond,
                    label=label,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    confidence=scores[cond],
                    note=note,
                )
            )
    return out


def _finalize_result(
    backend_used: str,
    scores: dict[str, float],
    observations: list[str],
    intake: IntakeData,
    regions: list[HighlightRegion] | None = None,
    model_red_flag: bool = False,
    model_red_flag_reason: str = "",
    raw_meta: dict[str, Any] | None = None,
) -> AnalysisResult:
    clean_scores = {
        c: round(max(0.0, min(1.0, float(scores.get(c, 0.0)))), 2)
        for c in CONDITIONS
    }

    red_flag_triggered = bool(intake.red_flag or model_red_flag)
    red_flag_reason = ""
    if intake.red_flag:
        red_flag_reason = (
            "You indicated a changing mole, bleeding spot, or severe/painful skin concern. "
            "Please have this assessed by a GP or dermatologist before booking cosmetic treatments."
        )
    elif model_red_flag:
        red_flag_reason = (
            model_red_flag_reason
            or "A visual area of concern was noted that should be checked by a GP or dermatologist."
        )

    final_regions = regions if regions else _default_regions_for_conditions(clean_scores)
    detected = [
        c for c, s in sorted(clean_scores.items(), key=lambda kv: kv[1], reverse=True) if s >= 0.35
    ]
    for r in final_regions:
        if r.condition not in detected:
            detected.append(r.condition)

    if not detected and not red_flag_triggered:
        top = max(clean_scores.items(), key=lambda kv: kv[1])[0]
        detected = [top]

    return AnalysisResult(
        backend_used=backend_used,
        scores=clean_scores,
        detected_conditions=detected,
        observations=observations[:4],
        regions=final_regions,
        red_flag_triggered=red_flag_triggered,
        red_flag_reason=red_flag_reason,
        raw_meta=raw_meta or {},
    )


async def _analyze_ollama(img: Image.Image, intake: IntakeData) -> AnalysisResult:
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    b64 = _image_to_jpeg_b64(img)
    payload = {
        "model": ollama_model,
        "stream": False,
        "format": "json",
        "messages": [
            {
                "role": "user",
                "content": _build_vision_prompt(intake),
                "images": [b64],
            }
        ],
    }
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(f"{ollama_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data.get("message", {}).get("content", "{}")
    parsed = _extract_json(content)
    return _finalize_result(
        backend_used=f"ollama:{ollama_model}",
        scores=parsed.get("scores", {}),
        observations=parsed.get("observations", []),
        intake=intake,
        regions=_parse_regions(parsed.get("regions")),
        model_red_flag=bool(parsed.get("red_flag", False)),
        model_red_flag_reason=str(parsed.get("red_flag_reason", "")),
    )


async def _analyze_gemini(img: Image.Image, intake: IntakeData) -> AnalysisResult:
    api_key = (
        os.getenv("GOOGLE_AI_STUDIO_KEY", "").strip()
        or os.getenv("VERTEX_GEMINI_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "GOOGLE_AI_STUDIO_KEY / GEMINI_API_KEY is not set."
        )
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    b64 = _image_to_jpeg_b64(img)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _build_vision_prompt(intake)},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        if not resp.is_success and resp.status_code in (400, 401, 403):
            # Some AQ.-prefixed keys are Vertex AI Express keys rather than AI Studio keys
            vertex_url = (
                f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/{model}:generateContent"
            )
            v_resp = await client.post(
                vertex_url, headers={"x-goog-api-key": api_key}, json=payload
            )
            if v_resp.is_success:
                resp = v_resp
        if not resp.is_success:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {err_msg}")
        data = resp.json()

    text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )
    parsed = _extract_json(text)
    return _finalize_result(
        backend_used=f"gemini:{model}",
        scores=parsed.get("scores", {}),
        observations=parsed.get("observations", []),
        intake=intake,
        regions=_parse_regions(parsed.get("regions")),
        model_red_flag=bool(parsed.get("red_flag", False)),
        model_red_flag_reason=str(parsed.get("red_flag_reason", "")),
    )


async def _analyze_openai(img: Image.Image, intake: IntakeData) -> AnalysisResult:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export OPENAI_API_KEY or choose another backend."
        )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    b64 = _image_to_jpeg_b64(img)
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _build_vision_prompt(intake)},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions", headers=headers, json=payload
        )
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"]
    parsed = _extract_json(text)
    return _finalize_result(
        backend_used=f"openai:{model}",
        scores=parsed.get("scores", {}),
        observations=parsed.get("observations", []),
        intake=intake,
        regions=_parse_regions(parsed.get("regions")),
        model_red_flag=bool(parsed.get("red_flag", False)),
        model_red_flag_reason=str(parsed.get("red_flag_reason", "")),
    )


def _analyze_pytorch(img: Image.Image, intake: IntakeData) -> AnalysisResult:
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Custom PyTorch model not found at {MODEL_PATH}. "
            "Run train.py with your labeled images first, or switch to Ollama / Demo / Cloud API."
        )
    try:
        import torch
        from torchvision import models, transforms
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch/torchvision not installed in this venv. Install them to use local_pytorch mode."
        ) from exc

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    classes: list[str] = checkpoint["classes"]
    arch: str = checkpoint.get("arch", "efficientnet_b0")

    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(classes))
    else:
        raise RuntimeError(f"Unsupported architecture in checkpoint: {arch}")

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    raw_scores = {cls: float(prob) for cls, prob in zip(classes, probs)}
    scores = {c: raw_scores.get(c, 0.0) for c in CONDITIONS}
    observations = [
        f"Custom local model confidence — {c}: {round(scores[c] * 100)}%"
        for c in CONDITIONS
        if scores[c] >= 0.35
    ]
    if not observations:
        observations = ["No strong signs of the 3 target concerns detected by the local model."]

    return _finalize_result(
        backend_used="local_pytorch:efficientnet_b0",
        scores=scores,
        observations=observations,
        intake=intake,
    )


def _find_peak_box(
    heatmap: np.ndarray,
    box_w: float = 0.16,
    box_h: float = 0.13,
    y_min: float = 0.22,
    y_max: float = 0.78,
) -> tuple[float, float, float]:
    """Find the highest-signal patch strictly inside the central face oval."""
    h, w = heatmap.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Elliptical face mask centered at (0.50, 0.50) with radii (0.28, 0.32)
    nx = (xx / max(w, 1) - 0.50) / 0.28
    ny = (yy / max(h, 1) - 0.50) / 0.32
    face_mask = (nx * nx + ny * ny) <= 1.0
    face_mask &= (yy / max(h, 1) >= y_min) & (yy / max(h, 1) <= y_max)

    masked = np.where(face_mask, heatmap, -1.0)
    iy, ix = np.unravel_index(np.argmax(masked), masked.shape)
    cy = iy / max(h, 1)
    cx = ix / max(w, 1)
    x = max(0.20, min(0.80 - box_w, cx - box_w / 2))
    y = max(0.18, min(0.82 - box_h, cy - box_h / 2))
    peak_val = float(max(0.0, masked[iy, ix]))
    return round(x, 3), round(y, 3), peak_val


def _analyze_demo(img: Image.Image, intake: IntakeData) -> AnalysisResult:
    """Offline demo mode that locates visual signal hotspots inside the face oval."""
    thumb = img.copy()
    thumb.thumbnail((160, 160))
    arr = np.asarray(thumb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Redness map -> acne/blemish proxy (cheeks / lower face)
    red_map = np.clip(r - (g + b) * 0.5, 0.0, 1.0)
    acne_x, acne_y, _ = _find_peak_box(red_map, 0.16, 0.13, y_min=0.35, y_max=0.78)

    # 2. Local tone/dark-spot contrast -> hyperpigmentation proxy (cheeks / mid-face)
    center_patch = gray[
        int(gray.shape[0] * 0.25) : int(gray.shape[0] * 0.75),
        int(gray.shape[1] * 0.25) : int(gray.shape[1] * 0.75),
    ]
    mean_gray = float(center_patch.mean()) if center_patch.size else float(gray.mean())
    pigment_map = np.abs(gray - mean_gray)
    pig_x, pig_y, _ = _find_peak_box(pigment_map, 0.18, 0.14, y_min=0.30, y_max=0.74)

    # 3. Horizontal texture energy -> fine lines proxy (forehead / upper face)
    grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    wrinkle_x, wrinkle_y, _ = _find_peak_box(grad_y, 0.24, 0.11, y_min=0.20, y_max=0.48)

    redness_excess = float(np.clip(red_map.mean() * 4.0, 0.0, 0.45))
    tone_variance = float(np.clip(arr.std() * 1.4, 0.0, 0.45))
    texture_energy = float(np.clip(grad_y.mean() * 8.0, 0.0, 0.45))

    scores = {
        "acne": round(min(1.0, 0.35 + redness_excess), 2),
        "hyperpigmentation": round(min(1.0, 0.32 + tone_variance), 2),
        "wrinkles": round(min(1.0, 0.30 + texture_energy), 2),
    }

    regions = [
        HighlightRegion(
            id="reg_1",
            condition="acne",
            label="Redness / Blemish Zone",
            x=acne_x,
            y=acne_y,
            w=0.18,
            h=0.15,
            confidence=scores["acne"],
            note="Tap to view clarifying facials, peels, and LED options.",
        ),
        HighlightRegion(
            id="reg_2",
            condition="hyperpigmentation",
            label="Tone / Pigment Zone",
            x=pig_x,
            y=pig_y,
            w=0.20,
            h=0.16,
            confidence=scores["hyperpigmentation"],
            note="Tap to view brightening facials and resurfacing options.",
        ),
        HighlightRegion(
            id="reg_3",
            condition="wrinkles",
            label="Fine Lines / Texture Zone",
            x=wrinkle_x,
            y=wrinkle_y,
            w=0.26,
            h=0.12,
            confidence=scores["wrinkles"],
            note="Tap to view firming, peptide, and collagen treatments.",
        ),
    ]

    observations = [
        "Demo mode active — hotspots are placed using offline tone, redness, and texture cues. Switch to Ollama or Gemini/OpenAI for full AI vision."
    ]
    return _finalize_result(
        backend_used="demo_offline",
        scores=scores,
        observations=observations,
        intake=intake,
        regions=regions,
    )


async def analyze_skin(
    img: Image.Image, intake: IntakeData, backend: str = "demo"
) -> AnalysisResult:
    backend = backend.strip().lower()
    if backend == "ollama":
        return await _analyze_ollama(img, intake)
    if backend == "gemini":
        return await _analyze_gemini(img, intake)
    if backend == "openai":
        return await _analyze_openai(img, intake)
    if backend == "pytorch":
        return _analyze_pytorch(img, intake)
    return _analyze_demo(img, intake)
