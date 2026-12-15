# Skin Pre-Consultation AI (Local MVP)

A local proof-of-concept web app for ingesting mobile selfies, checking photo quality, analyzing **3 skin conditions** (`acne`, `hyperpigmentation`, `wrinkles`), and recommending clinic treatments + consultation booking.

## Quick Start (Local)

```bash
cd skin-ai-mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser (or `http://<your-computer-local-ip>:8000` from your phone on the same Wi-Fi to test mobile selfie capture).

## AI Backends (Pluggable)

You can switch backends directly in the web UI:

1. **Demo Mode (`demo`)** — Runs 100% offline with zero setup so you and your wife can test the UI, photo quality checks, and treatment recommendations immediately.
2. **Local Ollama VLM (`ollama`)** — 100% offline local vision LLM.
   ```bash
   ollama pull qwen2.5vl:7b   # or llama3.2-vision
   export OLLAMA_MODEL=qwen2.5vl:7b
   ```
3. **Custom PyTorch Classifier (`pytorch`)** — Train your own model on labeled images:
   - Organize images into `data/train/{acne,hyperpigmentation,wrinkles,clear_skin}` and `data/val/{...}`.
   - Install PyTorch: `pip install torch torchvision`
   - Train: `python train.py --data-dir ./data --epochs 12`
   - This saves `models/skin_classifier.pt`, which `app.py` loads automatically in `pytorch` mode.
4. **Cloud Vision API (`gemini` or `openai`)** — Set `GEMINI_API_KEY` or `OPENAI_API_KEY` before starting `uvicorn`.

## Customizing Her Treatments

Edit `treatments.json` to match her exact clinic name, treatment names, descriptions, durations, and home-care tips.
