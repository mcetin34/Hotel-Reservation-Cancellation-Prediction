from pathlib import Path
import joblib
import pandas as pd


def load():
    p = joblib.load(Path(__file__).with_name("hotel_model.joblib"))
    if list(p["model"][-1].feature_names_in_) != p["columns"]:
        raise ValueError("Model and training columns disagree.")
    return p


def options(p, field):
    return [int(c.removeprefix(field + "_")) for c in p["columns"]
            if c.startswith(field + "_")]


def encode(p, row):
    cats = p["categorical_columns"]
    for field in cats:
        if row[field] not in options(p, field):
            raise ValueError("Unknown category for " + field)
    df = pd.get_dummies(pd.DataFrame([row]), columns=cats, dtype=int)
    expected = p["columns"]
    missing = set(expected) - set(df)
    if set(df) - set(expected) or any(not c.startswith(tuple(k + "_" for k in cats)) for c in missing):
        raise ValueError("Unexpected booking fields.")
    return df.reindex(columns=expected, fill_value=0)


def predict(p, row):
    model = p["model"]
    return float(model.predict_proba(encode(p, row))[0, list(model.classes_).index(1)])
