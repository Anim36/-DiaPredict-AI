# Diabetes Risk API (ML + Web UI)

এই প্রজেক্টে ছোট ট্যাবুলার ডেটাসেট (Pima Indians Diabetes) দিয়ে একটি lightweight ML মডেল ট্রেইন করা হয় এবং FastAPI দিয়ে ওয়েব/UI + Web API আউটপুট দেখানো হয়।

## Setup

```bash
cd diabetes-risk-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train model

```bash
python train.py
```

এতে `artifacts/model.joblib` তৈরি হবে।

## Run API

```bash
uvicorn app.main:app --reload --port 8000
```

- Web UI: `GET /`
- Predict (JSON): `POST /api/predict`
- Health: `GET /health`

## Notes

- এই ডেমোতে model output হল **diabetes probability** (0-1)।
- এটি মেডিক্যাল ডায়াগনসিস নয়।

