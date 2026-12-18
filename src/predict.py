"""Route a message from the command line, or test the model on hand-written messages
that are NOT in the dataset.

    python src/predict.py "where is my parcel?"
    python src/predict.py            # runs the hand-written test
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text  # noqa: E402

model = joblib.load(ROOT / "models" / "ticket_model.joblib")

HANDWRITTEN = [  # (message, correct department)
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


def route(message):
    """Return (department, confidence) for one message."""
    probs = model.predict_proba([clean_text(message)])[0]
    best = probs.argmax()
    return model.classes_[best], probs[best]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        dept, conf = route(" ".join(sys.argv[1:]))
        print(f"{dept} ({conf:.0%})")
    else:
        correct = 0
        for msg, expected in HANDWRITTEN:
            dept, conf = route(msg)
            correct += dept == expected
            mark = "OK" if dept == expected else "XX"
            print(f"{mark}  {msg[:60]:62} -> {dept:12} {conf:4.0%}  (expected {expected})")
        print(f"\nHand-written accuracy: {correct}/{len(HANDWRITTEN)}")
