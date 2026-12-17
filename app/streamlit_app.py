"""TicketRouter web app.  Run:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text  # noqa: E402

CONFIDENCE_THRESHOLD = 0.60

st.set_page_config(page_title="TicketRouter", page_icon="🎫", layout="wide")


@st.cache_resource
def load_models():
    return (joblib.load(ROOT / "models" / "category_model.joblib"),
            joblib.load(ROOT / "models" / "intent_model.joblib"))


cat_model, intent_model = load_models()


def route(texts):
    clean = [clean_text(t) for t in texts]
    proba = cat_model.predict_proba(clean)
    intents = intent_model.predict(clean)
    return clean, proba, intents


def keywords(clean, label, n=5):
    """Words in this message that pushed it towards `label` (TF-IDF value x LR weight)."""
    tfidf, clf = cat_model.named_steps["tfidf"], cat_model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    x = tfidf.transform([clean]).toarray().ravel()
    contrib = x * clf.coef_[list(clf.classes_).index(label)]
    names = tfidf.get_feature_names_out()
    order = contrib.argsort()[::-1]
    return [(names[i], float(contrib[i])) for i in order[:n] if contrib[i] > 0]


st.title("🎫 TicketRouter")
st.caption("Automatically route customer support tickets to the right department · CS446 Machine Learning project")

tab1, tab2, tab3 = st.tabs(["Route a ticket", "Batch routing (CSV)", "Model report"])

with tab1:
    examples = ["", "I was charged twice for my last order, I want my money back",
                "how do I change the delivery address for my parcel?",
                "I forgot my password and can't log in",
                "is there a fee if I end my contract early?",
                "let me talk to a real person please"]
    ex = st.selectbox("Try an example (or type your own below)", examples)
    msg = st.text_area("Customer message", value=ex, height=100)
    if st.button("Route ticket", type="primary") and msg.strip():
        clean, proba, intents = route([msg])
        p = proba[0]
        order = np.argsort(p)[::-1]
        classes = cat_model.classes_
        top, conf = classes[order[0]], p[order[0]]
        c1, c2, c3 = st.columns(3)
        c1.metric("Department", top)
        c2.metric("Confidence", f"{conf:.0%}")
        c3.metric("Specific intent", intents[0].replace("_", " "))
        if conf < CONFIDENCE_THRESHOLD:
            st.warning("Low confidence: flag this ticket for manual review.")
        st.subheader("Top-3 departments")
        st.bar_chart(pd.DataFrame({"probability": p[order[:3]]}, index=classes[order[:3]]))
        kw = keywords(clean[0], top)
        if kw:
            st.subheader("Why? Keywords that drove the decision")
            st.write(" · ".join(f"**{w}**" for w, _ in kw))
        with st.expander("Preprocessed text"):
            st.code(clean[0] or "(empty after cleaning)")

with tab2:
    st.write("Upload a CSV with a column of customer messages.")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        data = pd.read_csv(up)
        col = st.selectbox("Message column", data.columns)
        _, proba, intents = route(data[col].astype(str).tolist())
        data["department"] = cat_model.classes_[proba.argmax(axis=1)]
        data["confidence"] = proba.max(axis=1).round(3)
        data["intent"] = intents
        data["needs_review"] = data.confidence < CONFIDENCE_THRESHOLD
        st.bar_chart(data.department.value_counts())
        st.dataframe(data, use_container_width=True)
        st.download_button("Download routed tickets", data.to_csv(index=False), "routed_tickets.csv", "text/csv")

with tab3:
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    st.write(f"Dataset: **{m['raw_rows']:,}** messages → **{m['clean_rows']:,}** after cleaning and de-duplication · "
             f"{m['categories']} departments · {m['intents']} intents")
    st.dataframe(pd.DataFrame(m["results"]).set_index("model").round(4), use_container_width=True)
    figs = sorted((ROOT / "reports" / "figures").glob("*.png"))
    cols = st.columns(2)
    for i, f in enumerate(figs):
        cols[i % 2].image(str(f), caption=f.stem[3:].replace("_", " "))
