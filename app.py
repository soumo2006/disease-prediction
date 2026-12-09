import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
BUNDLE_PATH = BASE_DIR / "disease_prediction_bundle.pkl"
LOGGER = logging.getLogger("medisense")
LLM_MODEL = "openai/gpt-oss-120b"

load_dotenv(BASE_DIR / ".env")

bundle: dict[str, Any] | None = None
model: Any = None
label_encoder: Any = None
symptom_columns: list[str] = []
symptom_lookup: dict[str, str] = {}
groq_client: Groq | None = None


def _bundle_value(data: dict[str, Any], primary: str, fallback: str) -> Any:
    return data.get(primary) or data.get(fallback)


def _symptom_key(value: str) -> str:
    return " ".join(value.strip().lower().replace("_", " ").split())


def _load_artifacts() -> None:
    global bundle, model, label_encoder, symptom_columns, symptom_lookup, groq_client

    if not BUNDLE_PATH.is_file():
        raise RuntimeError(f"Model bundle was not found at {BUNDLE_PATH}")

    loaded_bundle = joblib.load(BUNDLE_PATH)
    if not isinstance(loaded_bundle, dict):
        raise RuntimeError("The model bundle must be a dictionary.")

    loaded_model = _bundle_value(loaded_bundle, "model", "Model")
    loaded_encoder = _bundle_value(loaded_bundle, "label_encoder", "LabelEncoder")
    loaded_columns = _bundle_value(loaded_bundle, "symptom_columns", "Symptom_columns")
    if loaded_model is None or loaded_encoder is None or not loaded_columns:
        raise RuntimeError(
            "The model bundle must contain model, label_encoder, and symptom_columns."
        )
    if not callable(getattr(loaded_model, "predict_proba", None)):
        raise RuntimeError("The bundled model does not support predict_proba().")

    columns = [str(column) for column in loaded_columns]
    normalized = {_symptom_key(column): column for column in columns}
    if len(normalized) != len(columns):
        raise RuntimeError("The model bundle contains ambiguous symptom column names.")

    bundle = loaded_bundle
    model = loaded_model
    label_encoder = loaded_encoder
    symptom_columns = columns
    symptom_lookup = normalized
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_client = Groq(api_key=api_key) if api_key else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="MediSense AI",
    description="AI-assisted preliminary symptom awareness and wellness guidance.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictionRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list)


def _decode_label(class_value: Any) -> str:
    try:
        encoded = int(class_value)
        if float(class_value) == encoded:
            return str(label_encoder.inverse_transform([encoded])[0])
    except (TypeError, ValueError, OverflowError, AttributeError):
        pass
    return str(class_value)


def _confidence(probability: float) -> str:
    if probability > 0.70:
        return "High"
    if probability >= 0.35:
        return "Moderate"
    return "Low"


def _build_prompt(
    symptoms: list[str],
    predicted_disease: str,
    probability: float,
    confidence: str,
) -> str:
    symptoms_str = ", ".join(symptoms)
    return f"""
### i) Role
You are a warm, empathetic health and wellness advisor for India. Your domain is preliminary symptom awareness, safe home-care guidance, and timely doctor consultation.

### ii) Task
Analyze the user's reported symptoms and Random Forest ML disease prediction below, explain how these symptoms may relate to the predicted condition in simple terms, and generate personalized, actionable wellness advice.

### iii) Constraints (Boundaries)
- Keep the advice practical, empathetic, and strictly non-clinical (do not present a final medical diagnosis or prescribe medicines).
- Only use the provided symptoms and ML prediction metrics; do not assume unstated age, gender, or medical history.
- Do not use Markdown tables or make unrealistic promises.
- Keep each section concise (2–3 bullet points maximum).
- If Confidence Level is High, include eSanjeevani or the 104 India health helpline in the precautions section.
- Mention urgent professional care for severe or rapidly worsening symptoms without trying to diagnose an emergency.
- Write the complete advisory in clear, natural English. Keep the exact English section headings below so the application can organize them.

### iv) Output Format
Respond strictly in Markdown using these exact headings:
## 🔍 Disease & Symptom Analysis
## 🏠 Home Care & Comfort Routine
## 🥗 Hydration & Nutrition Habits
## 🩺 Doctor Consultation & Precautions
## 💡 Advisor's Quick Recommendation

### v) One-Shot Example
Example Input: Reported Symptoms: itching, skin rash, nodal skin eruptions, Predicted Disease: Fungal infection, Probability: 94.0% (High).
Example Output:
## 🔍 Disease & Symptom Analysis
- Your **94.0% (High)** prediction for **Fungal infection** is a model estimate based on your reported symptoms (**itching, skin rash, nodal skin eruptions**), not a confirmed diagnosis.
- These symptoms can have different causes; a qualified clinician can assess them in context.
## 🏠 Home Care & Comfort Routine
- Keep the affected skin area clean and dry after bathing or sweating.
- Wear loose, breathable clothing and avoid sharing personal fabrics.
## 🥗 Hydration & Nutrition Habits
- Drink fluids regularly and choose balanced, nourishing meals.
- Rest as needed and follow your usual dietary requirements.
## 🩺 Doctor Consultation & Precautions
- Avoid starting prescription treatments without advice from a qualified clinician.
- Consult a doctor if symptoms spread, persist, or cause concern; in India, eSanjeevani or 104 may provide guidance.
## 💡 Advisor's Quick Recommendation
- Note how your symptoms change and seek professional advice if they do not improve.

### vi) Fallback
If the input values are invalid, missing, empty symptoms, out of range (e.g., probability outside 0–1), or completely unrelated to symptoms and disease prediction, do not generate advice—simply print: "Invalid or unrelated input data. Please provide valid symptoms and disease prediction metrics."

---
### Current User Input to Analyze:
- Reported Symptoms: {symptoms_str}
- Predicted Disease: {predicted_disease}
- Prediction Probability: {probability:.1%}
- Confidence Level: {confidence}
"""


def _get_ai_advice(
    symptoms: list[str], disease: str, probability: float, tier: str
) -> str:
    if groq_client is None:
        raise HTTPException(
            status_code=503,
            detail="AI advisory is unavailable because GROQ_API_KEY is not configured.",
        )

    prompt = _build_prompt(symptoms, disease, probability, tier)
    try:
        completion = groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a warm, empathetic health and wellness advisor for India. "
                        "Provide preliminary symptom awareness, not a medical diagnosis."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            stream=False,
        )
    except Exception as exc:
        LOGGER.exception("Groq advisory request failed.")
        raise HTTPException(
            status_code=502,
            detail="The AI advisory service could not complete the request. Please try again.",
        ) from exc

    advice = completion.choices[0].message.content if completion.choices else None
    if not advice or not advice.strip():
        LOGGER.error("Groq returned an empty advisory response.")
        raise HTTPException(
            status_code=502,
            detail="The AI advisory service returned an empty response. Please try again.",
        )
    return advice.strip()


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/medisense-config.js", include_in_schema=False)
def frontend_config() -> FileResponse:
    return FileResponse(STATIC_DIR / "medisense-config.js", media_type="application/javascript")


@app.get("/api/symptoms")
def get_symptoms() -> dict[str, list[dict[str, str]]]:
    if not symptom_columns:
        raise HTTPException(status_code=503, detail="Symptom model is not initialized.")
    entries = [
        {"value": value, "label": value.replace("_", " ").strip().title()}
        for value in symptom_columns
    ]
    entries.sort(key=lambda item: (item["label"].casefold(), item["value"]))
    return {"symptoms": entries}


@app.get("/api/diseases")
def get_diseases() -> dict[str, list[str]]:
    if label_encoder is None:
        raise HTTPException(status_code=503, detail="Disease model is not initialized.")
    return {"diseases": [str(disease) for disease in label_encoder.classes_]}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    if model is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Prediction model is not initialized.")

    valid: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for submitted in request.symptoms:
        if not isinstance(submitted, str) or not submitted.strip():
            continue
        canonical = symptom_lookup.get(_symptom_key(submitted))
        if canonical is None:
            invalid.append(submitted)
        elif canonical not in seen:
            valid.append(canonical)
            seen.add(canonical)

    if invalid:
        raise HTTPException(
            status_code=400,
            detail="One or more symptoms are not supported. Select symptoms from the available list.",
        )
    if not valid:
        raise HTTPException(status_code=400, detail="Select at least one valid symptom.")

    feature_row = pd.DataFrame(
        [[int(column in seen) for column in symptom_columns]],
        columns=symptom_columns,
    )
    try:
        probabilities = np.asarray(model.predict_proba(feature_row))[0]
        classes = list(model.classes_)
        if len(classes) != len(probabilities):
            raise ValueError("Model class and probability counts do not match.")
        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:3]
        top_predictions = [
            {"disease": _decode_label(class_value), "probability": float(probability)}
            for class_value, probability in ranked
        ]
    except Exception as exc:
        LOGGER.exception("Model prediction failed.")
        raise HTTPException(
            status_code=500, detail="The prediction model could not process these symptoms."
        ) from exc

    if not top_predictions:
        raise HTTPException(status_code=500, detail="The model returned no predictions.")

    primary = top_predictions[0]
    confidence = _confidence(primary["probability"])
    advice = _get_ai_advice(
        valid, primary["disease"], primary["probability"], confidence
    )
    return {
        "predicted_disease": primary["disease"],
        "probability": primary["probability"],
        "confidence_level": confidence,
        "top_predictions": top_predictions,
        "ai_advice": advice,
    }
