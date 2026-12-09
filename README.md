# MediSense AI

A mobile-first FastAPI web application that uses a bundled Random Forest model to provide preliminary symptom estimates and English-language, AI-assisted wellness guidance.

> **Health disclaimer:** This app provides informational estimates, not a medical diagnosis or a substitute for professional care. Seek help from a qualified healthcare professional for health concerns or urgent symptoms.

## Features

- Selection-only symptom intake using the model's supported symptom list.
- Top-three model estimates and confidence tier.
- English-language wellness guidance from Groq.
- India-focused health information, condition warning signs, and PDF report export.
- The model artifact is included in this repository so predictions work after setup.

## Requirements

- Python 3.9 or newer.
- A Groq API key for AI-generated advice.

## Run locally

From the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then start the server:

```powershell
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

On macOS or Linux, activate the environment with `source .venv/bin/activate` and copy `.env.example` to `.env` using `cp .env.example .env`.

## API

- `GET /api/symptoms` — supported symptom values and display labels.
- `GET /api/diseases` — disease labels supported by the model.
- `POST /api/predict` — accepts `{"symptoms": ["itching", "skin rash"]}` and returns estimates and AI advice.

## Deployment

GitHub stores the source code; it does not run the FastAPI server. Deploy the app to a Python web host and configure `GROQ_API_KEY` as a private environment variable in that host's settings. Do not commit `.env` or paste API keys into source code.

## Model artifact

`disease_prediction_bundle.pkl` is loaded by the application at startup. The dependency range in `requirements.txt` keeps scikit-learn compatible with the serialized model.
