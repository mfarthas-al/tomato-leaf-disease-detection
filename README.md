# Tomato Leaf Disease Detection

Multi-disease detection for tomato leaves using YOLOv8, built as my component of
**TomatoDoc**, our final-year research project at SLIIT (R26-SE-032, 2026): an
AI-driven decision support app for tomato farmers in Sri Lanka.

A farmer takes a photo of a tomato leaf in the mobile app. The system checks that
the photo is a tomato leaf, finds every disease visible on it, and returns
treatment advice drawn from an agricultural knowledge base.

## What it does

- **Detects multiple diseases in one photo:** Early Blight, Late Blight and Leaf
  Miner, plus healthy leaves, using a YOLOv8 object detection model.
- **Rejects photos that aren't tomato leaves:** an EfficientNet classifier runs
  first, so unrelated images never reach the detector.
- **Gives treatment advice:** a Retrieval-Augmented Generation (RAG) advisor finds
  the relevant guidance in a curated knowledge base (ChromaDB) and Gemini writes
  the answer from it.
- **Keeps scan history:** each scan is saved to Firestore so farmers can look back
  at past results.
- **Runs in the cloud:** a Flask REST API in a Docker container on Google Cloud Run,
  used by a React Native (Expo) mobile app.

## Repository layout

```
pipeline/
  stage1_data_preparation/   merge datasets and create train/val/test splits
  stage2_model_training/     train YOLOv8 models (n, s and m variants)
  stage3_evaluation/         evaluate and compare the trained models
  stage4_inference/          production API (app_mobile.py), leaf validator,
                             RAG advisor (rag.py, ingest.py, knowledge_base.json)
output/metrics/              evaluation charts and results
mobile-app-module/           disease detection screens and API client from the
                             TomatoDoc React Native app
Dockerfile                   container image for Google Cloud Run
```

## Technologies

Python, PyTorch, Ultralytics YOLOv8, EfficientNet, OpenCV, Flask, ChromaDB,
Sentence Transformers, Gemini API, Docker, Google Cloud Run, Firestore,
React Native (Expo)

## Running the API locally

Datasets and trained model weights are not included in this repository because of
their size.

```bash
pip install -r pipeline/stage4_inference/requirements.txt
cd pipeline/stage4_inference
python ingest.py        # build the knowledge base vector store
python app_mobile.py    # starts the API on port 5002
```

The API expects the YOLOv8 weights at `models/yolov8s_compare/weights/best.pt`,
the leaf validator at `models/leaf_validator.pth`, and a `GEMINI_API_KEY`
environment variable for treatment advice.

## About the project

TomatoDoc was built by a team of four. This repository contains only my part:
leaf disease detection. The other components (nutrient deficiency, fruit disease,
disease monitoring and price prediction) were built by my teammates.

Supervisor: Mr Bimal Gunapala. Co-supervisor: Mr Eishan Weerasinghe.

## Author

Mohamed Farthas - [github.com/mfarthas-al](https://github.com/mfarthas-al)
