<div align="center">

# MediSense AI

### A clearer first step when you are not feeling your best.

**A mobile-first symptom check-in with machine-learning estimates and practical, AI-assisted wellness guidance.**

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Interface](https://img.shields.io/badge/UI-Mobile--first-0D9488?style=for-the-badge)](#experience)
[![Language](https://img.shields.io/badge/Guidance-English-0284C7?style=for-the-badge)](#)

<br>

**[Explore the app](https://github.com/soumo2006/disease-prediction)** &nbsp; · &nbsp;
**[Get started](#-get-started)** &nbsp; · &nbsp;
**[API reference](#-api-at-a-glance)**

</div>

<br>

> [!IMPORTANT]
> **Health information, not a diagnosis.** MediSense AI provides preliminary, AI-assisted estimates for general awareness. It cannot confirm or rule out a condition, and it is not a substitute for a qualified healthcare professional. For severe or rapidly worsening symptoms, seek urgent medical care.

<br>

## The idea

Health information can feel overwhelming when all you have is a list of symptoms. MediSense AI brings a few useful steps together in one calm, approachable experience: choose symptoms from the model's list, review the model's estimates, and get practical wellness guidance in English.

It is designed to support a conversation with a clinician—not replace one.

<br>

## ✦ Experience

<table>
<tr>
<td width="50%" valign="top">

### 01 &nbsp; Choose, don't type

Select one or more supported symptoms from a searchable, selection-only list. Quick-pick examples make it easy to try the check-in.

</td>
<td width="50%" valign="top">

### 02 &nbsp; See the model's view

Review the leading estimate, its model probability and confidence tier, plus two additional outputs for comparison.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 03 &nbsp; Get practical guidance

Groq generates concise, English-language wellness suggestions with home-care considerations and reminders about when to consult a professional.

</td>
<td width="50%" valign="top">

### 04 &nbsp; Keep a useful summary

Explore India-focused health context and warning signs, then copy, print, or download a PDF report to share with a clinician.

</td>
</tr>
</table>

<br>

## Under the hood

<div align="center">

| Web experience | Prediction API | Advisory |
|:---:|:---:|:---:|
| HTML · Tailwind CSS · JavaScript | FastAPI · scikit-learn · pandas · NumPy | Groq · `openai/gpt-oss-120b` |

</div>

The bundled Random Forest model has **131 symptom features** and **41 disease labels**. The app builds its prediction input from the original model feature names; the classifier returns its top three estimates, which are kept distinct from the AI-generated wellness advice.

<br>

## ⚡ Get started

### 1 · Clone the project

```bash
git clone https://github.com/soumo2006/disease-prediction.git
cd disease-prediction
```

### 2 · Create an environment and install dependencies

**Windows · PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS · Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

### 3 · Add your Groq key and launch

Add your key to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Then run:

```bash
uvicorn app:app --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)**. The model-based estimate works from the bundled artifact; a Groq key is needed for AI-generated advice.

<br>

## ⇄ API at a glance

| Method | Endpoint | Purpose |
|:--|:--|:--|
| `GET` | `/api/symptoms` | List supported symptom values and display labels. |
| `GET` | `/api/diseases` | List disease labels in the model. |
| `POST` | `/api/predict` | Return the leading estimate, top three model outputs, confidence tier, and AI advice. |

**Example request**

```json
{
  "symptoms": ["itching", "skin rash"]
}
```

Unknown symptoms are rejected rather than silently passed to the classifier. The model input uses the exact supported feature names from the bundled artifact.

<br>

## ☁️ Deploying · Vercel + Render

The repository includes a Render Blueprint for the FastAPI backend and a Vercel build configuration for the static frontend. Deploy the **Render backend first**, then configure the frontend with its URL.

### 1 · Deploy the API on Render

1. In Render, choose **New → Blueprint** and connect `soumo2006/disease-prediction`.
2. Render reads [`render.yaml`](./render.yaml) and creates the `medisense-soumo2006-api` web service.
3. Add `GROQ_API_KEY` to the service's **private environment variables** in Render, then deploy.
4. Wait for the service health check to pass. Its URL will look like `https://medisense-soumo2006-api.onrender.com`.

The Blueprint uses Render's free instance. Free services can spin down while idle, so the first request after inactivity may take longer.

### 2 · Deploy the frontend on Vercel

1. In Vercel, choose **Add New → Project** and import `soumo2006/disease-prediction`.
2. Keep the project root as the repository root; Vercel uses [`vercel.json`](./vercel.json) to build the static files from `static/`.
3. Add this environment variable for **Production** (and Preview too, if wanted):

   | Name | Value |
   |:--|:--|
   | `MEDISENSE_API_BASE_URL` | Your Render service origin, e.g. `https://medisense-soumo2006-api.onrender.com` |

   Use the origin only: no trailing slash and no `/api` path.
4. Deploy. The build creates `medisense-config.js` with the API origin; no secrets are included in the frontend.

The frontend sends prediction requests directly to Render. The backend permits browser CORS requests; keep the Groq key configured only on Render. GitHub does not host or run either service.

Never commit `.env`, API keys, or other credentials. If the Render service name is unavailable, update `name` in `render.yaml` and use the resulting service URL as `MEDISENSE_API_BASE_URL`.

<br>

## Project map

```text
.
├── app.py                         # FastAPI routes and model integration
├── static/
│   ├── index.html                 # Mobile-first single-page app
│   └── medisense-config.js        # Same-origin default for local/Render use
├── disease_prediction_bundle.pkl  # Bundled classifier, encoder, and features
├── disease_suggesion.py           # Original Groq advisory implementation
├── render.yaml                    # Render API service Blueprint
├── vercel.json                    # Vercel static frontend build
├── scripts/
│   └── build_frontend.mjs         # Injects the public Render API origin
├── requirements.txt
├── .env.example                   # Safe configuration template
└── .gitignore
```

<br>

## Safety & privacy

- Predictions are model outputs—not diagnoses, medical probabilities, or proof that a condition is present.
- AI suggestions are general, non-clinical information. Do not use them to delay professional assessment or treatment.
- The app does not ask for age, gender, or medical history. Avoid entering identifying or sensitive personal information.
- Keep your real Groq API key in `.env` locally or in your deployment provider's secret settings. `.env` is ignored by Git.

<br>

<div align="center">

**Built to make a symptom check-in feel a little clearer.**

<sub>MediSense AI · Preliminary wellness guidance · Always consult a qualified healthcare professional</sub>

</div>
