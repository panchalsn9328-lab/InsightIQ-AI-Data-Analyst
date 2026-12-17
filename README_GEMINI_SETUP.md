# InsightIQ — Gemini AI setup

## 1. Project structure
Keep `app.py` in the project root and put `ai_engine.py`, `analytics.py`, and `__init__.py` inside `modules/`.

## 2. Install dependencies
```bash
pip install -r requirements.txt
```

## 3. Add your Gemini API key
Create a `.env` file in the project root (same folder as `app.py`) and add:
```env
GEMINI_API_KEY=PASTE_YOUR_OWN_KEY_HERE
GEMINI_MODEL=gemini-4-hydrogen
```
Never upload `.env` to GitHub. Add `.env` to `.gitignore`.

For Streamlit Cloud, add `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in App settings → Secrets:
```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "gemini-4-hydrogen"
```

## 4. Run
```bash
python -m streamlit run app.py
```

## Privacy note
InsightIQ sends dataset metadata, aggregate numeric statistics, top category counts, and up to 8 sample rows to Gemini when you generate insights or ask a question. Do not use confidential or personally identifiable datasets unless you have permission to share them with the AI provider.
