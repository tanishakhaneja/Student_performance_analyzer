# Shared prediction function for website and API
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "saved_model"

def predict_student(student):
    if not (DIR / "ann.keras").exists():
        raise FileNotFoundError("First run: python train_model.py")
    cols = json.loads((DIR / "columns.json").read_text())
    missing = [name for name in cols if name not in student]
    if missing:
        raise ValueError("Missing: " + ", ".join(missing))
    try:
        row = pd.DataFrame([{name: float(student[name]) for name in cols}], columns=cols)
    except (TypeError, ValueError):
        raise ValueError("Please enter numeric values")
    if not np.isfinite(row.to_numpy()).all():
        raise ValueError("Please enter finite numbers")
    scaler = joblib.load(DIR / "scale.pkl")
    encoder = joblib.load(DIR / "classes.pkl")
    network = keras.models.load_model(DIR / "ann.keras")
    chances = network.predict(scaler.transform(row), verbose=0)[0]
    winner = int(np.argmax(chances))
    return {
        "performance": str(encoder.classes_[winner]),
        "confidence": round(float(chances[winner]), 4),
        "probabilities": {str(name): round(float(value), 4) for name, value in zip(encoder.classes_, chances)}
    }
