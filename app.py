from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("placement_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    # loads templates/place.html
    return render_template("place.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Prepare features in the same order used in training
    input_data = [
        int(data["gender"]),
        float(data["ssc_p"]),
        int(data["ssc_b"]),
        float(data["hsc_p"]),
        int(data["hsc_b"]),
        int(data["hsc_s"]),
        int(data["degree_t"]),
        float(data["degree_p"]),
        int(data["workex"]),
        float(data["etest_p"]),
        int(data["specialisation"]),
        float(data["mba_p"])
    ]

    input_array = np.array(input_data).reshape(1, -1)

    # Predict salary
    predicted_salary = model.predict(input_array)[0]

    response = {
        "predicted_salary": round(float(predicted_salary), 2),
        "placement_status": "Likely Placed" if predicted_salary > 200000 else "Placement Uncertain"
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)

