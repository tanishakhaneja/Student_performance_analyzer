# Flask API for the student performance project
from flask import Flask, request, jsonify
from predict import predict_student

app = Flask(__name__)

@app.get("/")
def index():
    return jsonify({"message": "Student Performance API", "prediction_route": "POST /predict"})

@app.post("/predict")
def predict():
    student = request.get_json(silent=True)
    if not isinstance(student, dict):
        return jsonify({"error": "Please send a JSON object"}), 400
    try:
        return jsonify(predict_student(student))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503

if __name__ == "__main__":
    app.run(port=5000, debug=True)
