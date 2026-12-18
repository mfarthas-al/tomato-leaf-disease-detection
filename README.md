# Tomato Leaf Disease Detection

Upload a photo of a tomato leaf and the system finds Early Blight, Late Blight and Leaf
Miner on it, even when more than one disease appears on the same leaf.

Built as my component of **TomatoDoc**, our final-year research project at SLIIT
(R26-SE-032, 2026): an AI-driven decision support system for tomato farmers in Sri Lanka.

**Live demo:** https://tomato-leaf-disease-detection-tau.vercel.app

## How it works

1. **Leaf check:** an EfficientNet image classifier confirms the photo shows a tomato leaf,
   so photos of other plants or objects are turned away.
2. **Disease detection:** a YOLOv8 object detection model finds and boxes every affected
   area on the leaf.
3. **Result and advice:** the website shows the marked-up photo, lists each disease found,
   and shows treatment and prevention steps for it from a curated knowledge base based mainly
   on Department of Agriculture Sri Lanka guidance.

The web demo shows the knowledge-base advice as written. The full TomatoDoc app (in
`research/`) uses Retrieval-Augmented Generation instead: it retrieves the relevant entries
from ChromaDB and has Gemini write a combined answer. That version needs more memory than
the free hosting plan allows.

## Repository layout

```
frontend/   React (Vite) website, hosted on Vercel
backend/    Flask API that runs both models with ONNX Runtime, hosted on Render
  models/                the trained models exported to ONNX
  knowledge_base.json    treatment and prevention advice, with sources
research/   the research work behind the models
  pipeline/            data preparation, YOLOv8 training, evaluation, leaf validator
                       training, and the original production API with RAG treatment advice
  output/metrics/      evaluation charts and results
  mobile-app-module/   disease detection screens from the TomatoDoc React Native app
.github/workflows/keep-alive.yml   pings the API every 10 minutes so it stays awake
render.yaml                        Render settings for the API
```

## Technologies

- **Machine learning:** Python, PyTorch, Ultralytics YOLOv8, EfficientNet, OpenCV, ONNX Runtime
- **Backend:** Flask, Gunicorn, hosted on Render
- **Frontend:** React, Vite, hosted on Vercel
- **Research version (TomatoDoc app):** RAG treatment advice with ChromaDB and the Gemini API,
  Firestore, Docker, Google Cloud Run, React Native (Expo)

## Run it locally

Backend (needs Python 3.11):

```bash
cd backend
pip install -r requirements.txt
python app.py
```

The API starts on http://localhost:5000.

Frontend (needs Node.js 18 or later), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. To point the site at a different API, copy `.env.example` to
`.env` and set `VITE_API_URL`.

## Deploy

**API on Render (free):**

1. In Render, choose **New > Blueprint** and select this repository. It reads `render.yaml`
   and creates the `tomato-leaf-disease-api` web service.
2. When it is live, open `https://<your-service>.onrender.com/health` to check it.

**Website on Vercel (free):**

1. In Vercel, choose **Add New > Project** and import this repository.
2. Set **Root Directory** to `frontend`. Vercel detects Vite automatically.
3. Add the environment variable `VITE_API_URL` with your Render URL, then deploy.

**Keep the API awake:** Render's free plan sleeps after 15 minutes without requests. In
GitHub, go to **Settings > Secrets and variables > Actions > Variables** and add a variable
named `API_URL` with your Render URL. The keep-alive workflow then calls `/health` every
10 minutes.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status check |
| POST | `/predict` | Form field `image` (JPG or PNG, up to 10 MB). Returns the diseases found, each detection's box and confidence, the marked-up image as base64 JPEG, and treatment advice from `backend/knowledge_base.json`. |

## About the project

TomatoDoc was built by a team of four. This repository contains only my part: leaf disease
detection. The other components (nutrient deficiency, fruit disease, disease monitoring and
price prediction) were built by my teammates.

Supervisor: Mr Bimal Gunapala. Co-supervisor: Mr Eishan Weerasinghe.

The sample photos on the website come from public tomato leaf datasets on Roboflow Universe,
published under CC BY 4.0.

## Author

Mohamed Farthas - [github.com/mfarthas-al](https://github.com/mfarthas-al)
