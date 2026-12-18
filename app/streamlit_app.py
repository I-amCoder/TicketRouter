"""TicketRouter web app.  Run:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text  # noqa: E402

CONFIDENCE_THRESHOLD = 0.60   # below this, a person should check the ticket

st.set_page_config(page_title="TicketRouter", page_icon="🎫")
model = st.cache_resource(lambda: joblib.load(ROOT / "models" / "ticket_model.joblib"))()

st.title("🎫 TicketRouter")
st.caption("Send a customer support message to the right department · CS446 Machine Learning project")

examples = ["", "I want my money back for my last order",
            "how do I change the delivery address for my parcel?",
            "I forgot my password and can't log in",
            "let me talk to a real person please"]
example = st.selectbox("Try an example, or type your own below", examples)
message = st.text_area("Customer message", value=example, height=100)

if st.button("Route ticket", type="primary") and message.strip():
    probs = model.predict_proba([clean_text(message)])[0]
    best = probs.argmax()
    col1, col2 = st.columns(2)
    col1.metric("Department", model.classes_[best])
    col2.metric("Confidence", f"{probs[best]:.0%}")
    if probs[best] < CONFIDENCE_THRESHOLD:
        st.warning("Low confidence: send this ticket to a person to check.")

with st.expander("Model report"):
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    st.write(f"{m['raw_rows']:,} messages → {m['clean_rows']:,} after cleaning · "
             f"{m['categories']} departments · best model: **{m['best_model']}**")
    st.dataframe(pd.DataFrame(m["results"]).set_index("model").round(4))
    for f in sorted((ROOT / "reports" / "figures").glob("*.png")):
        st.image(str(f))
