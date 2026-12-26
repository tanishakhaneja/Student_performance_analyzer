# Student performance prediction - model training
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from tensorflow import keras
from tensorflow.keras import layers

folder = Path(__file__).resolve().parent
model_folder = folder / "saved_model"
result_folder = folder / "results"
model_folder.mkdir(exist_ok=True)
result_folder.mkdir(exist_ok=True)

students = pd.read_csv(folder / "dataset" / "students.csv")
print("Dataset size:", students.shape)
print("Missing values:", students.isna().sum().sum())
print("Duplicates:", students.duplicated().sum())
print("Class counts:\n", students["performance_category"].value_counts())

# Student ID is not useful for predicting marks.
students = students.drop(columns="student_id").drop_duplicates().dropna()
inputs = [col for col in students.columns if col != "performance_category"]
X = students[inputs]
encoder = LabelEncoder()
y = encoder.fit_transform(students["performance_category"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# A simple machine learning model for comparison
logistic = LogisticRegression(max_iter=1200)
logistic.fit(X_train, y_train)
baseline_predictions = logistic.predict(X_test)
print("Logistic regression accuracy:", round(accuracy_score(y_test, baseline_predictions), 4))

# A small neural network with two hidden layers
keras.utils.set_random_seed(42)
network = keras.Sequential([
    layers.Input(shape=(len(inputs),)),
    layers.Dense(24, activation="relu"),
    layers.Dense(12, activation="relu"),
    layers.Dense(3, activation="softmax")
])
network.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
network.summary()
network.fit(
    X_train, y_train, validation_split=0.2,
    epochs=40, batch_size=32, verbose=1,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
)

scores = network.predict(X_test, verbose=0)
predicted = np.argmax(scores, axis=1)
print("\nANN accuracy:", round(accuracy_score(y_test, predicted), 4))
print(classification_report(y_test, predicted, target_names=encoder.classes_, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=encoder.classes_, cmap="Blues")
plt.title("Student performance - confusion matrix")
plt.tight_layout()
plt.savefig(result_folder / "confusion_matrix.png", dpi=130)
plt.close()

network.save(model_folder / "ann.keras")
joblib.dump(scaler, model_folder / "scale.pkl")
joblib.dump(encoder, model_folder / "classes.pkl")
joblib.dump(logistic, model_folder / "logistic_baseline.pkl")
(model_folder / "columns.json").write_text(json.dumps(inputs, indent=2))

summary = {
    "baseline_accuracy": float(accuracy_score(y_test, baseline_predictions)),
    "ann_accuracy": float(accuracy_score(y_test, predicted)),
    "classification_report": classification_report(y_test, predicted, target_names=encoder.classes_, output_dict=True, zero_division=0)
}
(result_folder / "scores.json").write_text(json.dumps(summary, indent=2))
print("\nSaved model and results successfully.")
