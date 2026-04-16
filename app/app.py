from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/churn_model.pkl", "rb"))
features = pickle.load(open("model/features.pkl", "rb"))

@app.route("/")
def home():
    return "Churn Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.json

        # Create full feature list with default 0
        data = [0] * len(features)

        for i, col in enumerate(features):
            if col in input_data:
                data[i] = input_data[col]

        data = np.array(data).reshape(1, -1)

        prediction = model.predict(data)[0]

        return jsonify({
            "churn": int(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)