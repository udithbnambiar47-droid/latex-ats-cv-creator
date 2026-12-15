# ATS CV Optimizer

FastAPI + one HTML page. The Gemini key stays on the server.

## Run locally (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# edit .env and set GEMINI_API_KEY
uvicorn app:app --reload
```

Open http://localhost:8000

## Deploy on Vercel

1. Push this folder to the root of a GitHub repository.
2. Import it in Vercel. Framework preset: **FastAPI**. Root Directory: empty.
3. Add the environment variable `GEMINI_API_KEY`, then deploy.
4. Check `/api/health` shows `"configured": true`.

## Before sharing the link

- Free tier: Google may use submitted CVs to improve its products. Enable billing
  for real users' CVs, then update the notice in `index.html`.
- Free limits are low and one CV uses about 5 requests. Check yours in AI Studio.
- The built-in rate limit is per server instance only. Add a rate limiting rule
  for `/api/analyze` and `/api/optimize` in the Vercel Firewall.

## Settings

| Variable | Default |
|---|---|
| `GEMINI_API_KEY` | required |
| `GEMINI_MODEL` | empty: `gemini-2.5-flash`, then `gemini-3.8-flash` if refused |
