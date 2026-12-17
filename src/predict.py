"""Route messages from the command line, and sanity-check on hand-written tickets
that are NOT in the dataset (real-world wording).

    python src/predict.py "where is my parcel?"
    python src/predict.py            # runs the hand-written test set
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text  # noqa: E402

cat_model = joblib.load(ROOT / "models" / "category_model.joblib")
intent_model = joblib.load(ROOT / "models" / "intent_model.joblib")

HANDWRITTEN = [  # (message, expected department)
    ("my parcel still hasn't arrived after 10 days", "DELIVERY"),
    ("I want to return these shoes and get my money back", "REFUND"),
    ("you charged my card twice!!", "PAYMENT"),
    ("can't log into my profile, forgot password", "ACCOUNT"),
    ("please send me the bill for march", "INVOICE"),
    ("I need to change the address where my stuff gets shipped", "SHIPPING"),
    ("stop sending me promotional emails", "SUBSCRIPTION"),
    ("your service is terrible, I want to file a complaint", "FEEDBACK"),
    ("how much does it cost to end my plan before the contract ends", "CANCEL"),
    ("connect me with an agent", "CONTACT"),
    ("I want to add another item to the order I placed yesterday", "ORDER"),
    ("do you accept easypaisa or jazzcash?", "PAYMENT"),
    ("how long does shipping to lahore take", "DELIVERY"),
    ("cancel my order please", "ORDER"),
    ("has my refund been processed yet", "REFUND"),
]


def route(msg):
    c = clean_text(msg)
    p = cat_model.predict_proba([c])[0]
    i = p.argmax()
    return cat_model.classes_[i], p[i], intent_model.predict([c])[0]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        dept, conf, intent = route(" ".join(sys.argv[1:]))
        print(f"{dept} ({conf:.0%})  intent={intent}")
    else:
        correct = 0
        for msg, exp in HANDWRITTEN:
            dept, conf, intent = route(msg)
            ok = dept == exp; correct += ok
            print(f"{'OK ' if ok else 'XX '} {msg[:60]:62} -> {dept:12} {conf:4.0%}  {intent}   (expected {exp})")
        print(f"\nHand-written accuracy: {correct}/{len(HANDWRITTEN)}")
