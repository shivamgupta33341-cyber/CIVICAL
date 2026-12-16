# CIVICAL — AI Deepfake Detection, AI-Image Forensics & Benchmark Studio

CIVICAL is a full-stack media authenticity and digital forensics application built with **FastAPI + PyTorch (DeepfakeBench XceptionNet & EfficientNet-B4 + SwinV2 & SigLIP AI-Generated Photo Detectors)** and **React + Vite + Tailwind CSS**.

## Core Capabilities
- **Image Deepfake & AI-Photo Check**: Upload images, check public URLs, or capture live webcam frames with MTCNN 5-landmark alignment, Haar Cascade fallback, face-swap deepfake detection, full-scene AI-generated photo detection (`SwinV2 + SigLIP` for Stable Diffusion, Midjourney, DALL-E, FLUX, Gemini), Grad-CAM explainability, and interactive blend sliders.
- **Batch Image Checker**: Inspect up to 30 images together and export CSV or PDF reports.
- **Video Deepfake Check**: Sample MP4 frames, plot timeline scores, and inspect peak-frame Grad-CAM.
- **Forensic Toolkit (ELA & 2D FFT)**: Model-agnostic Error Level Analysis, frequency spectrum inspection, and local sensor noise analysis (works even when no face is present).
- **EXIF & Privacy Stripper**: Inspect camera/AI-generator metadata and SHA-256 fingerprints, and download metadata-free images.
- **Model Comparison & Robustness Stress-Test Lab**: Compare XceptionNet vs EfficientNet-B4 and test score stability across JPEG compression, downscaling, blur, and noise.
- **Datasets & Live Benchmark Evaluation**: Built-in balanced Real/Fake datasets (`uadfv_frames`, `ciplab_real_vs_fake`, `openrl_deepfake_insight`, `openrl_ai_diffusion`) plus custom dataset import and interactive ROC/confusion matrix evaluation.
- **Google Gemini Forensic Copilot**: Multimodal visual artifact inspection, plain-English briefings, PDF narrative integration, and interactive Q&A (with offline fallback when no API key is configured).

## Setup & Run Locally

### 1. Backend (Python 3.11+)
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\backend\.venv\Scripts\python.exe backend\download_ai_models.py
cd backend
..\backend\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001 --reload
```
Optional: Set `GEMINI_API_KEY=...` in `backend\.env` (or configure it inside the **AI Copilot** UI).

### 2. Frontend (Node.js)
```powershell
npm --prefix frontend install
npm run dev
```
Open `http://localhost:5173`.

## Cloud Deployment (Hugging Face Spaces + Vercel)

### 1. Backend on Hugging Face Spaces (Docker, Free 16 GB RAM CPU Tier)
1. Create a new Space at `https://huggingface.co/new-space` with **SDK = Docker (Blank)** and **Hardware = CPU basic (16 GB)**.
2. Connect/push this repository (`Dockerfile` uses `backend/requirements.cloud.txt`, bakes FP16 SwinV2 & SigLIP weights via `backend/download_ai_models.py`, and listens on port `7860`).
3. Optional Space variables: `GEMINI_API_KEY`, `CORS_ORIGINS`. Your backend URL will look like `https://<hf-user>-<space-name>.hf.space`.

### 2. Frontend on Vercel (`frontend/`)
1. Import `shivamgupta33341-cyber/CIVICAL` in Vercel with **Root Directory = `frontend`** (Framework Preset: **Vite**).
2. Add Environment Variable `VITE_API_BASE` = your live backend URL (`https://<hf-user>-<space-name>.hf.space`).
3. Deploy — `frontend/vercel.json` handles SPA routing and `backend/app/main.py` allows `*.vercel.app` origins automatically.
