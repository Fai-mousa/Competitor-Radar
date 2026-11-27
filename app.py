"""Competitor Radar: early-warning system for mobile app reviews.

Flow: live Google Play search -> pick app + 2-4 rivals -> scrape reviews ->
engineer features -> benchmark two models (best Recall wins) -> competitor
dashboard + live triage -> Gemini 3.8 Flash executive report.
"""
import logging
import re
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as pgo
import streamlit as st
from google_play_scraper import Sort, app as gp_app, reviews as gp_reviews, search as gp_search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Competitor Radar", page_icon="📡", layout="wide")

# ----------------------------------------------------------------- constants
INK, TEAL, ALERT, AMBER, GREEN = "#0B2530", "#12808A", "#D1495B", "#C79A3B", "#2F9E73"
RIVAL_COLORS = ["#8A9BA8", "#C79A3B", "#7B6FA8", "#5E8C61"]
DEMO_IDS = ["com.ticktick.task", "com.todoist", "com.microsoft.todos", "com.anydo"]
FEATURES = ["text_len", "exclam_count", "thumbs_up", "crash_kw", "neg_kw", "hour"]

CRASH_KW = (r"crash|freez|froze|frozen|\bbug|glitch|error|broken|not working|doesn'?t work|"
            r"won'?t (?:open|load|sync)|force close|stuck|\blag|يتوقف|يعلق|مشكلة|خطأ")
NEG_KW = r"worst|terrible|awful|horrible|useless|garbage|trash|scam|rip ?off|waste|uninstall|hate|disappoint|refund|unusable"

TOPICS = {
    "Crashes & freezes": r"crash|freez|froze|frozen|force close|won'?t open|not opening|stuck|\bhang|يتوقف|يعلق|ينهار",
    "Sync problems": r"sync|مزامنة",
    "Login & account": r"log ?in|logged out|sign ?in|password|account|حساب|تسجيل الدخول",
    "Paywall & pricing": r"subscri|premium|paywall|pay(?:ing)? for|price|expensive|refund|اشتراك|مدفوع",
    "Reminders & alerts": r"notif|reminder|alarm|alert|إشعار|تنبيه",
    "Slow & laggy": r"slow|\blag|loading|battery|بطيء",
    "Lost data": r"lost|disappear|deleted|\bgone|missing|data loss|فقدت|اختفت",
}
ACTIONS = {
    "Crashes & freezes": "Pull crash logs for the latest release and consider a hotfix or staged rollback.",
    "Sync problems": "Audit sync conflicts and offline queues; publish a status note if a backend incident is open.",
    "Login & account": "Check auth error rates and add a clear recovery path (reset link, support contact).",
    "Paywall & pricing": "Review paywall placement and plan messaging; make free-tier limits explicit.",
    "Reminders & alerts": "Test notification delivery on the top Android OEMs and battery-saver modes.",
    "Slow & laggy": "Profile cold start and list rendering on low-end devices.",
    "Lost data": "Treat as severity 1: verify backups and restore flows, and reply to affected users directly.",
}

# ---------------------------------------------------------------------- style
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Manrope:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Manrope', sans-serif; color: {INK}; }}
h1, h2, h3, h4 {{ font-family: 'Sora', sans-serif; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 1.6rem; max-width: 1200px; }}
.hero {{ border-radius: 18px; padding: clamp(1.4rem, 4vw, 2.6rem); color: #fff; margin-bottom: 1rem;
  background: radial-gradient(circle at 92% 50%, rgba(18,128,138,.6) 0, rgba(18,128,138,0) 40%),
  repeating-radial-gradient(circle at 92% 50%, rgba(255,255,255,.08) 0 1px, transparent 1px 34px), {INK}; }}
.hero h1 {{ color: #fff; font-size: clamp(1.8rem, 5vw, 2.8rem); margin: 0 0 .4rem 0; }}
.hero p {{ color: #C9D8DE; max-width: 560px; margin: 0; font-size: 1.05rem; line-height: 1.5; }}
.stepper {{ display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1.2rem; }}
.step {{ padding: .35rem .85rem; border-radius: 999px; border: 1px solid #CBD6DB; color: #5B7580;
  font-size: .85rem; background: #fff; }}
.step.done {{ border-color: {TEAL}; color: {TEAL}; font-weight: 600; }}
.tag {{ display: inline-block; padding: .15rem .6rem; border-radius: 6px; font-weight: 600; font-size: .9rem;
  background: #E8EEF0; margin-bottom: .4rem; }}
.tag.primary {{ background: {TEAL}; color: #fff; }}
.verdict {{ border-left: 5px solid var(--c); background: #fff; padding: 1rem 1.2rem; border-radius: 8px; }}
.verdict h3 {{ margin: 0 0 .3rem 0; color: var(--c); }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #E1E8EB; border-radius: 12px; padding: .7rem .9rem; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{ background: {TEAL}; border: 0; }}
:focus-visible {{ outline: 3px solid {AMBER} !important; outline-offset: 2px; }}
footer {{ visibility: hidden; }}
</style>
""",
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------- helpers
def get_api_key() -> str:
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        key = ""
    return key or st.session_state.get("manual_key", "")


def clean_text(t) -> str:
    t = "" if t is None else str(t)
    t = re.sub(r"https?://\S+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def featurize(d: pd.DataFrame) -> pd.DataFrame:
    low = d["text"].str.lower()
    return pd.DataFrame({
        "text_len": d["text"].str.len(),
        "exclam_count": d["text"].str.count("!"),
        "thumbs_up": d["thumbs_up"],
        "crash_kw": low.str.count(CRASH_KW),
        "neg_kw": low.str.count(NEG_KW),
        "hour": d["hour"],
    })


def style_fig(fig, height=340):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Manrope, sans-serif", color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def risk_level(p: float):
    if p >= 0.65:
        return "High", ALERT
    if p >= 0.35:
        return "Medium", AMBER
    return "Low", GREEN


def topic_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of critical reviews per app that mention each topic."""
    crit = df[(df["critical_is"] == 1) & (df["text"].str.len() > 0)]
    rows = {}
    for name, g in crit.groupby("app_name"):
        low = g["text"].str.lower()
        rows[name] = {t: round(100 * low.str.contains(p, regex=True).mean(), 1) for t, p in TOPICS.items()}
    return pd.DataFrame(rows).T if rows else pd.DataFrame(columns=list(TOPICS))


def app_stats(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("app_name").agg(
        reviews=("score", "size"), avg_rating=("score", "mean"),
        critical_pct=("critical_is", "mean"), avg_likes=("thumbs_up", "mean")).reset_index()
    s["critical_pct"] *= 100
    return s.round(2)


# ----------------------------------------------------------- data + modelling
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_reviews(app_id: str, n: int, lang: str, country: str):
    out, _ = gp_reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=n)
    return out


def build_dataset(catalog, ids, n, lang, country):
    frames, notes = [], []
    for aid in ids:
        title = catalog[aid]["title"]
        st.write(f"Fetching up to {n} reviews for **{title}**")
        try:
            raw = fetch_reviews(aid, n, lang, country)
        except Exception as e:  # network, bad id, blocked
            notes.append(f"{title}: could not fetch reviews ({type(e).__name__}).")
            continue
        if not raw:
            notes.append(f"{title}: no reviews found for {lang}/{country}. Try another language or country.")
            continue
        f = pd.DataFrame(raw)
        f["app_name"], f["app_id"] = title, aid
        frames.append(f)
    if not frames:
        raise ValueError("No reviews were fetched for any selected app.")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("reviewId").dropna(subset=["score", "at"])
    df["text"] = df["content"].map(clean_text)
    df = df.rename(columns={"thumbsUpCount": "thumbs_up"})
    df["thumbs_up"] = df["thumbs_up"].fillna(0).astype(int)
    df["at"] = pd.to_datetime(df["at"])
    df["hour"] = df["at"].dt.hour
    df["critical_is"] = (df["score"] <= 2).astype(int)
    df = pd.concat([df, featurize(df)[["text_len", "exclam_count", "crash_kw", "neg_kw"]]], axis=1)
    cols = ["app_name", "app_id", "at", "score", "text", "thumbs_up", "hour",
            "text_len", "exclam_count", "crash_kw", "neg_kw", "critical_is"]
    return df[cols], notes


def train_models(df: pd.DataFrame):
    X, y = df[FEATURES], df["critical_is"]
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 10:
        raise ValueError("Not enough critical (or non-critical) reviews to train. Fetch more reviews or add apps.")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    models = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    rows, cms = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Precision": precision_score(yte, pred, zero_division=0),
                     "Recall": recall_score(yte, pred, zero_division=0)})
        cms[name] = confusion_matrix(yte, pred, labels=[0, 1])
    table = pd.DataFrame(rows).set_index("Model")
    winner = table["Recall"].sort_values(ascending=False).index[0]  # stable: ties keep first
    return models, table, cms, winner, len(Xte)


def importances(model, name) -> pd.Series:
    raw = model.feature_importances_ if name == "Random Forest" else abs(model.named_steps["clf"].coef_[0])
    s = pd.Series(raw, index=FEATURES)
    return (100 * s / s.sum()).sort_values()


# --------------------------------------------------------------------- report
def build_prompt(d) -> str:
    df, primary = d["df"], d["primary"]
    stats = app_stats(df).to_string(index=False)
    topics = topic_table(df).to_string()
    samples = []
    for name, g in df[(df.critical_is == 1) & (df.text.str.len() > 20)].groupby("app_name"):
        top = g.sort_values("thumbs_up", ascending=False).head(4)
        samples.append(f"[{name}]\n" + "\n".join(f"- ({r.score}★, {r.thumbs_up} likes) {r.text[:220]}" for r in top.itertuples()))
    return f"""You are a senior product analyst. Our app is "{primary}". Write an executive competitor report in markdown.

DATA (live Google Play reviews)
App statistics (critical_pct = share of reviews rated 1-2 stars):
{stats}

Share (%) of critical reviews mentioning each topic:
{topics}

Most-liked critical reviews:
{chr(10).join(samples)}

Best model: {d['winner']} (recall {d['table'].loc[d['winner'], 'Recall']:.2f}).

STRUCTURE
1. Executive summary (3 sentences max)
2. Competitor technical weaknesses: one short section per competitor, with evidence from the data
3. Priorities for {primary}: 5 ranked items, each with impact, effort and the evidence behind it
4. Risks to watch in the next 30 days
Use only the data above. Do not invent numbers."""


def local_report(d) -> str:
    df, primary = d["df"], d["primary"]
    stats, topics = app_stats(df).set_index("app_name"), topic_table(df)
    lines = [f"# Executive report: {primary}", "", "_Generated locally (no Gemini key configured)._", ""]
    ours = stats.loc[primary]
    lines += [f"{primary} averages {ours.avg_rating:.2f} stars with {ours.critical_pct:.1f}% critical reviews.", "", "## Competitor weaknesses"]
    for name in stats.index:
        if name != primary and name in topics.index:
            top = topics.loc[name].sort_values(ascending=False).head(2)
            lines.append(f"- **{name}** ({stats.loc[name].critical_pct:.1f}% critical): " +
                         ", ".join(f"{t} ({v:.0f}% of complaints)" for t, v in top.items()))
    lines += ["", f"## Priorities for {primary}"]
    if primary in topics.index:
        for i, (t, v) in enumerate(topics.loc[primary].sort_values(ascending=False).head(3).items(), 1):
            lines.append(f"{i}. **{t}** ({v:.0f}% of complaints): {ACTIONS[t]}")
    return "\n".join(lines)


def gemini_report(d, key: str) -> str:
    from google import genai
    client = genai.Client(api_key=key)
    return client.models.generate_content(model="gemini-3.8-flash", contents=build_prompt(d)).text


# ------------------------------------------------------------------------ app
ss = st.session_state
ss.setdefault("catalog", {})

with st.sidebar:
    st.markdown("### Settings")
    lang = st.text_input("Review language", "en", help="Two-letter code, e.g. en, ar")
    country = st.text_input("Store country", "us", help="Two-letter code, e.g. us, eg, sa")
    st.markdown("### Gemini")
    if get_api_key():
        st.success("API key found")
    else:
        st.text_input("Gemini API key", type="password", key="manual_key",
                      help="Add GEMINI_API_KEY to Streamlit Secrets in production.")
        st.caption("No key: the report falls back to a local summary.")
    if st.button("Start over"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

d = ss.get("data")
st.markdown(
    '<div class="hero"><h1>Competitor Radar</h1>'
    "<p>Search Google Play, pick your app and its rivals, and see which complaints are about to hurt your rating.</p></div>",
    unsafe_allow_html=True,
)
steps = [("Find apps", bool(ss["catalog"])), ("Run analysis", bool(d)), ("Explore results", bool(d)),
         ("Executive report", bool(ss.get("report")))]
st.markdown('<div class="stepper">' + "".join(
    f'<span class="step {"done" if ok else ""}">{"✓ " if ok else ""}{name}</span>' for name, ok in steps) + "</div>",
    unsafe_allow_html=True)

tab_find, tab_model, tab_dash, tab_triage, tab_report = st.tabs(
    ["Find apps", "Model comparison", "Dashboard", "Triage", "AI report"])

# ---------------------------------------------------------------- tab: find
with tab_find:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Search the store")
        with st.form("search_form"):
            q = st.text_input("App name", placeholder="Talabat, Careem, a banking app…")
            submitted = st.form_submit_button("Search Google Play", type="primary")
        if submitted and q.strip():
            try:
                for r in gp_search(q.strip(), n_hits=12, lang=lang, country=country):
                    ss["catalog"][r["appId"]] = {"title": r.get("title", r["appId"]), "icon": r.get("icon", ""),
                                                 "developer": r.get("developer", ""), "score": r.get("score")}
            except Exception as e:
                st.error(f"Search failed ({type(e).__name__}). Check your connection and try again.")
        elif submitted:
            st.warning("Type an app name first.")

        def load_demo():
            for aid in DEMO_IDS:
                try:
                    a = gp_app(aid, lang=lang, country=country)
                    ss["catalog"][aid] = {"title": a["title"], "icon": a.get("icon", ""),
                                          "developer": a.get("developer", ""), "score": a.get("score")}
                except Exception:
                    ss["catalog"][aid] = {"title": aid, "icon": "", "developer": "", "score": None}
            ss["primary_sel"], ss["comp_sel"] = DEMO_IDS[0], DEMO_IDS[1:]

        st.button("Load task-manager demo (TickTick vs 3 rivals)", on_click=load_demo)

        if ss["catalog"]:
            cat = pd.DataFrame([{"icon": v["icon"], "title": v["title"], "developer": v["developer"],
                                 "rating": v["score"], "appId": k} for k, v in ss["catalog"].items()])
            st.dataframe(cat, hide_index=True,
                         column_config={"icon": st.column_config.ImageColumn(" ", width="small"),
                                        "rating": st.column_config.NumberColumn(format="%.1f")})
        else:
            st.info("No apps yet. Search by name or load the demo to get started.")

    with right:
        st.subheader("Choose who to compare")
        ids = list(ss["catalog"])
        fmt = lambda i: f"{ss['catalog'][i]['title']}  ({i})"
        primary_id = st.selectbox("Your app", ids, format_func=fmt, key="primary_sel", disabled=not ids)
        comp_opts = [i for i in ids if i != primary_id]
        ss["comp_sel"] = [c for c in ss.get("comp_sel", []) if c in comp_opts]
        comp_ids = st.multiselect("Competitors (2 to 4)", comp_opts, format_func=fmt, key="comp_sel",
                                  max_selections=4, disabled=not ids)
        n_reviews = st.slider("Reviews per app", 200, 2000, 600, step=100)
        ready = bool(primary_id) and 2 <= len(comp_ids) <= 4
        if ids and not ready:
            st.caption("Pick 2 to 4 competitors to continue.")
        if st.button("Run analysis", type="primary", disabled=not ready):
            with st.status("Running analysis", expanded=True) as status:
                try:
                    chosen = [primary_id] + comp_ids
                    df, notes = build_dataset(ss["catalog"], chosen, n_reviews, lang, country)
                    primary_name = ss["catalog"][primary_id]["title"]
                    if primary_name not in set(df["app_name"]):
                        raise ValueError(f"No reviews were found for your app ({primary_name}).")
                    if df["app_name"].nunique() < 2:
                        raise ValueError("Only one app returned reviews, so there is nothing to compare.")
                    st.write("Training Logistic Regression and Random Forest")
                    models, table, cms, winner, n_test = train_models(df)
                    ss["data"] = dict(df=df, primary=primary_name, models=models, table=table, cms=cms,
                                      winner=winner, n_test=n_test, notes=notes,
                                      fetched=datetime.now().strftime("%Y-%m-%d %H:%M"))
                    ss.pop("report", None)
                    status.update(label="Analysis complete. Open the other tabs.", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="Analysis stopped", state="error")
                    st.error(str(e))
            st.rerun() if ss.get("data") else None

    d = ss.get("data")
    if d:
        for n in d["notes"]:
            st.warning(n)
        no_text = int((d["df"]["text_len"] == 0).sum())
        st.success(f"{len(d['df']):,} reviews from {d['df']['app_name'].nunique()} apps loaded at {d['fetched']}. "
                   f"{no_text} had no text; they stay in the data with text length 0.")


def need_data():
    st.info("Run the analysis in **Find apps** first.")


# --------------------------------------------------------------- tab: model
with tab_model:
    if not d:
        need_data()
    else:
        w, table = d["winner"], d["table"]
        st.markdown(f'<div class="verdict" style="--c:{TEAL}"><h3>{w} selected</h3>'
                    f"It caught the most critical reviews (recall {table.loc[w, 'Recall']:.0%}), so it powers triage and the dashboard.</div>",
                    unsafe_allow_html=True)
        st.write("")
        shown = table.style.format("{:.3f}").apply(
            lambda r: [f"background-color:#DDF0EF; font-weight:600" if r.name == w else "" for _ in r], axis=1)
        st.dataframe(shown)
        st.caption(f"Evaluated on a stratified 25% hold-out ({d['n_test']} reviews), random_state=42, "
                   "class_weight=balanced. Recall matters most here: a missed critical complaint costs more than a false alarm.")
        c1, c2 = st.columns(2)
        for col, (name, cm) in zip((c1, c2), d["cms"].items()):
            fig = px.imshow(cm, text_auto=True, aspect="equal", color_continuous_scale=["#FFFFFF", TEAL],
                            x=["Not critical", "Critical"], y=["Not critical", "Critical"],
                            labels=dict(x="Predicted", y="Actual"), title=name)
            fig.update_coloraxes(showscale=False)
            col.plotly_chart(style_fig(fig, 320))
        imp = importances(d["models"][w], w)
        fig = px.bar(imp, orientation="h", title=f"What drives the {w} predictions (%)", color_discrete_sequence=[TEAL])
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        st.plotly_chart(style_fig(fig, 300))

# ----------------------------------------------------------- tab: dashboard
with tab_dash:
    if not d:
        need_data()
    else:
        df, primary = d["df"], d["primary"]
        stats = app_stats(df)
        order = [primary] + [a for a in stats["app_name"] if a != primary]
        cmap = {primary: TEAL, **{a: RIVAL_COLORS[i % 4] for i, a in enumerate(order[1:])}}
        base = stats.set_index("app_name")
        cols = st.columns(len(order))
        for col, a in zip(cols, order):
            r = base.loc[a]
            with col:
                st.markdown(f'<span class="tag {"primary" if a == primary else ""}">{a}</span>', unsafe_allow_html=True)
                if a == primary:
                    st.metric("Average rating", f"{r.avg_rating:.2f} ★")
                    st.metric("Critical reviews", f"{r.critical_pct:.1f}%")
                else:
                    st.metric("Average rating", f"{r.avg_rating:.2f} ★",
                              delta=f"{r.avg_rating - base.loc[primary].avg_rating:+.2f} vs ours", delta_color="off")
                    st.metric("Critical reviews", f"{r.critical_pct:.1f}%",
                              delta=f"{r.critical_pct - base.loc[primary].critical_pct:+.1f} pts vs ours", delta_color="off")
        g1, g2 = st.columns(2)
        fig = px.bar(stats, x="app_name", y="avg_rating", color="app_name", color_discrete_map=cmap,
                     title="Average rating", text_auto=".2f")
        fig.update_layout(xaxis_title=None, yaxis_title=None, yaxis_range=[0, 5])
        g1.plotly_chart(style_fig(fig))
        fig = px.bar(stats, x="app_name", y="critical_pct", color="app_name", color_discrete_map=cmap,
                     title="Critical reviews (1–2 stars, %)", text_auto=".1f")
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        g2.plotly_chart(style_fig(fig))
        dist = (df.groupby(["app_name", "score"]).size().groupby(level=0).transform(lambda s: 100 * s / s.sum())
                .reset_index(name="pct"))
        fig = px.bar(dist, x="pct", y="app_name", color=dist["score"].astype(str), orientation="h",
                     title="Rating distribution (%)", category_orders={"app_name": order[::-1]},
                     color_discrete_sequence=[ALERT, "#E58F65", "#E8D8A0", "#9CCBB0", GREEN])
        fig.update_layout(xaxis_title=None, yaxis_title=None, showlegend=True, legend_title="Stars", barmode="stack")
        st.plotly_chart(style_fig(fig, 300).update_layout(showlegend=True))
        tt = topic_table(df)
        if not tt.empty:
            fig = px.imshow(tt.loc[[a for a in order if a in tt.index]], text_auto=".0f", aspect="auto",
                            color_continuous_scale=["#FFFFFF", ALERT],
                            title="What critical reviews complain about (% of each app's critical reviews)")
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style_fig(fig, 360))
            st.caption("Rows are apps, columns are topics. A review can mention several topics.")

# -------------------------------------------------------------- tab: triage
with tab_triage:
    if not d:
        need_data()
    else:
        st.subheader("Score a new review")
        a, b = st.columns([3, 2], gap="large")
        with a:
            with st.form("triage_form"):
                txt = st.text_area("Review text", "App keeps crashing after the update and my tasks are gone!!!", height=130)
                c1, c2 = st.columns(2)
                likes = c1.number_input("Likes on the review", 0, 100000, 0)
                hour = c2.slider("Hour posted", 0, 23, datetime.now().hour)
                go_btn = st.form_submit_button("Score this review", type="primary")
        with b:
            if go_btn:
                if not txt.strip():
                    st.warning("Write a review to score.")
                else:
                    row = pd.DataFrame([{"text": clean_text(txt), "thumbs_up": likes, "hour": hour}])
                    proba = float(d["models"][d["winner"]].predict_proba(featurize(row)[FEATURES])[0][1])
                    level, color = risk_level(proba)
                    fig = pgo.Figure(pgo.Indicator(
                        mode="gauge+number", value=proba * 100, number=dict(suffix="%", font=dict(color=color)),
                        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color),
                                   steps=[dict(range=[0, 35], color="#E4F3EC"), dict(range=[35, 65], color="#F6EFD9"),
                                          dict(range=[65, 100], color="#F7E1E4")])))
                    st.plotly_chart(style_fig(fig, 220))
                    low = row["text"][0].lower()
                    hits = [t for t, p in TOPICS.items() if re.search(p, low)]
                    if level == "High":
                        msg = "Escalate today and reply publicly within 24 hours, asking for device and app version."
                    elif level == "Medium":
                        msg = "Queue for the next triage round and watch for similar reports."
                    else:
                        msg = "No action needed. Include it in the weekly sentiment review."
                    extra = "".join(f"<li>{ACTIONS[t]}</li>" for t in hits[:3]) if level != "Low" else ""
                    st.markdown(f'<div class="verdict" style="--c:{color}"><h3>{level} risk</h3>{msg}'
                                f'{"<ul>" + extra + "</ul>" if extra else ""}</div>', unsafe_allow_html=True)
                    if hits:
                        st.caption("Topics detected: " + ", ".join(hits))
            else:
                st.info("Submit a review to see its risk of being a critical complaint.")

# --------------------------------------------------------------- tab: report
with tab_report:
    if not d:
        need_data()
    else:
        key = get_api_key()
        if st.button("Generate executive report", type="primary"):
            with st.spinner("Writing the report…"):
                try:
                    ss["report"] = gemini_report(d, key) if key else local_report(d)
                except Exception as e:
                    logging.getLogger(__name__).exception(
                        "Gemini request failed; showing the local summary instead"
                    )
                    ss["report"] = local_report(d)
                    st.warning(f"Gemini request failed ({type(e).__name__}); showing the local summary instead.")
        if ss.get("report"):
            st.markdown(ss["report"])
        else:
            st.info("Generate the report to compare competitor weaknesses and get ranked priorities.")
        c1, c2 = st.columns(2)
        c1.download_button("Download report (TXT)", ss.get("report", ""), "executive_report.txt",
                           disabled=not ss.get("report"))
        c2.download_button("Download cleaned data (CSV)", d["df"].to_csv(index=False).encode("utf-8-sig"),
                           "cleaned_reviews.csv", mime="text/csv")
