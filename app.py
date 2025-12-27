from flask import Flask, request, jsonify
import pickle
import pandas as pd
import os

app = Flask(__name__)

# -------------------------
# Load Model
# -------------------------
MODEL_PATH = r"C:\Users\kedar\Downloads\Pro\RidgeModel.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except FileNotFoundError:
    model = None
    print(f"Error: Model file not found at {MODEL_PATH}")

# -------------------------
# Home Page (UI)
# -------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if model is None:
        return "<h2>Error: Model file not found. Please check the server.</h2>"

    if request.method == "POST":
        try:
            location = request.form["location"]
            total_sqft = float(request.form["total_sqft"])
            bhk = int(request.form["bhk"])
            bath = int(request.form["bath"])

            # Prepare input as DataFrame with correct column names
            X = pd.DataFrame([[location, total_sqft, bhk, bath]],
                             columns=["location", "total_sqft", "bhk", "bath"])

            prediction = round(model.predict(X)[0], 2)

        except Exception as e:
            prediction = f"Error: {e}"

    return f"""
    <html>
        <head>
            <title>House Price Prediction</title>
        </head>
        <body style="font-family: Arial; margin: 40px;">
            <h2>House Price Prediction (ML Model)</h2>

            <form method="post">
                <label>Location:</label><br>
                <input type="text" name="location" required><br><br>

                <label>Total Area (sqft):</label><br>
                <input type="number" name="total_sqft" required><br><br>

                <label>BHK:</label><br>
                <input type="number" name="bhk" required><br><br>

                <label>Bathrooms:</label><br>
                <input type="number" name="bath" required><br><br>

                <button type="submit">Predict Price</button>
            </form>

            <h3>Predicted Price: {prediction if prediction else "—"}</h3>
        </body>
    </html>
    """

# -------------------------
# API Endpoint
# -------------------------
@app.route("/predict", methods=["POST"])
def predict_api():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        data = request.json
        X = pd.DataFrame([[data["location"], data["total_sqft"], data["bhk"], data["bath"]]],
                         columns=["location", "total_sqft", "bhk", "bath"])
        prediction = model.predict(X)
        return jsonify({"predicted_price": float(prediction[0])})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# -------------------------
# Run App
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
