import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
MY_API_KEY=os.getenv("GROQ_API_KEY")
client=Groq(api_key=MY_API_KEY)
llm_model = "openai/gpt-oss-120b"
bundle_path = Path(__file__).resolve().with_name("disease_prediction_bundle.pkl")
bundle = joblib.load(bundle_path)
ml_model = bundle["model"]
le = bundle["label_encoder"] 
symptom_columns = bundle["symptom_columns"]
def predict_disease(user_symptoms):
    input_data = pd.DataFrame(0, index=[0], columns=symptom_columns)
    for sym in user_symptoms:
        clean_sym = sym.strip().lower().replace("_", " ")
        for col in symptom_columns:
            if col.lower() == clean_sym:
                input_data[col] = 1
                break

    probs = ml_model.predict_proba(input_data)[0]
    best_idx = np.argmax(probs)

    predicted_disease = le.inverse_transform([best_idx])[0]
    probability = float(probs[best_idx])
    return predicted_disease, probability


def get_ai_suggestion(
    symptoms,
    predicted_disease,
    probability,
):
    if probability > 0.70:
        confidence_level = "High"
    elif probability >= 0.35:
        confidence_level = "Moderate"
    else:
        confidence_level = "Low"

    symptoms_str = ", ".join(symptoms) if isinstance(symptoms, list) else str(symptoms)

    prompt = f"""
### i) Role
You are a warm, empathetic health and wellness advisor for India. Your domain is preliminary symptom awareness, safe home-care guidance, and timely doctor consultation prevention.

### ii) Task
Analyze the user's reported symptoms and Random Forest ML disease prediction below, explain how these symptoms relate to the predicted condition in simple terms, and generate personalized, actionable wellness advice.

### iii) Constraints (Boundaries)
- Keep the advice practical, empathetic, and strictly non-clinical (do not make a final medical diagnosis or prescribe medicines).
- Only use the provided symptoms and ML prediction metrics; do not assume unstated age, gender, or medical history.
- Do not use Markdown tables or make unrealistic promises.
- Keep each section concise (2–3 bullet points max).
- If Confidence Level is High, include the eSanjeevani or 104 India health helpline in the precautions section.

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
- Your **94.0% (High)** prediction for **Fungal infection** directly aligns with your reported symptoms (**itching, skin rash, nodal skin eruptions**).
- Fungal skin conditions are common in humid climates and generally respond well to timely dermatological care.
## 🏠 Home Care & Comfort Routine
- Keep the affected skin area clean, cool, and thoroughly dry after bathing or sweating.
- Wear loose, breathable cotton clothing and avoid sharing towels or personal fabrics.
## 🥗 Hydration & Nutrition Habits
- Drink 2–3 liters of water daily to support overall skin healing and hydration.
- Reduce excess sugary foods and focus on balanced, home-cooked meals.
## 🩺 Doctor Consultation & Precautions
- Avoid applying unprescribed steroid creams, as they can worsen fungal infections.
- Please consult a certified doctor or dermatologist if the rash spreads or causes discomfort—you can also reach out to **eSanjeevani** or call **104** in India for free medical guidance.
## 💡 Advisor's Quick Recommendation
- Gently wash and pat dry the affected skin tonight.
- Switch to clean, loose cotton clothes immediately.
- Schedule a quick consultation with a local physician or dermatologist.

### vi) Fallback
If the input values are invalid, missing, empty symptoms, out of range (e.g., probability outside 0–1), or completely unrelated to symptoms and disease prediction, do not generate advice—simply print: "Invalid or unrelated input data. Please provide valid symptoms and disease prediction metrics."

---
### Current User Input to Analyze:
- Reported Symptoms: {symptoms_str}
- Predicted Disease: {predicted_disease}
- Prediction Probability: {probability:.1%}
- Confidence Level: {confidence_level}
"""
    completion = client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "system",
                "content": "You are a warm, empathetic health and wellness advisor for India. Your domain is preliminary symptom awareness, safe home-care guidance, and timely doctor consultation prevention.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.3,
        stream=True,
    )
    full_text = ""
    for chunk in completion:
        content = chunk.choices[0].delta.content or ""
        print(content, end="", flush=True)
        full_text += content
    print()
    return full_text


if __name__ == "__main__":
    # ২. ইউজারের লক্ষণ দিয়ে ML প্রেডিকশন + LLM সাজেশন চালানো
    user_symptoms = ["itching", "skin rash", "nodal skin eruptions"]

    disease, prob = predict_disease(user_symptoms)
    print(f"Predicted Disease: {disease} ({prob:.1%})\n")

    get_ai_suggestion(
        symptoms=user_symptoms,
        predicted_disease=disease,
        probability=prob,
    )