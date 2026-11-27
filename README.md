# Competitor Radar

Early-warning system and dynamic competitor analysis for Google Play apps.
Search any app, compare it with 2–4 rivals, detect critical (1–2 star) complaints with ML, and get an AI executive report.

**Live app:** _add your Streamlit Community Cloud link here_

## Features
- Live Google Play search (`google-play-scraper`), pick your app + 2–4 competitors, choose reviews per app
- Automatic scraping, cleaning and feature engineering: text length, exclamation marks, likes, crash keywords, negative-tone keywords, posting hour
- Target `critical_is = 1` when rating ≤ 2
- Benchmark: Logistic Regression vs Random Forest (`random_state=42`) with Accuracy, Precision, Recall and confusion matrices; the highest-Recall model is selected automatically
- Dashboard: `st.metric` cards, rating and complaint charts, complaint-topic heatmap
- Live triage form: risk probability (`predict_proba`) plus recommended actions
- Gemini 3.8 Flash executive report; downloads as TXT and cleaned CSV

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
For Gemini reports, create `.streamlit/secrets.toml` with:
```toml
GEMINI_API_KEY = "your-actual-key"
```
Without a key the report falls back to a local summary.

## Deploy (Streamlit Community Cloud)
1. Push this folder to GitHub (`secrets.toml` is git-ignored).
2. Create the app from the repo, main file `app.py`.
3. App settings → Secrets → add `GEMINI_API_KEY = "..."`.

## Project structure
```
app.py            # the whole app
requirements.txt
PROPOSAL.md       # freelance pitch (100–150 words)
.streamlit/       # theme + local secrets (do not commit secrets.toml)
```

## Design notes
- **Why Recall:** missing a real critical complaint costs more than a false alarm, so the model that catches the most is chosen.
- **Imbalance:** `class_weight="balanced"` and a stratified split.
- **Edge cases:** apps with no reviews are skipped with a warning, reviews without text are kept (text length 0), duplicates removed, training stops with a clear message if a class is too small.
