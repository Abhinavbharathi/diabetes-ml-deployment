# ============================================================
# DIABETES PREDICTION - FLASK API + NGROK
# ============================================================

# ------------------------------------------------------------
# 1. Install required packages
# ------------------------------------------------------------

!pip install flask pyngrok joblib -q


# ------------------------------------------------------------
# 2. Imports
# ------------------------------------------------------------

from flask import Flask, request, jsonify
import joblib
import pandas as pd

from google.colab import userdata
from pyngrok import ngrok


# ------------------------------------------------------------
# 3. Create Flask application
# ------------------------------------------------------------

app = Flask(__name__)


# ------------------------------------------------------------
# 4. Load trained Logistic Regression model
# ------------------------------------------------------------

MODEL_PATH = "logistic_regression_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print("Error loading model:", e)
    raise


# ------------------------------------------------------------
# 5. Define expected input columns
# ------------------------------------------------------------

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]


# ------------------------------------------------------------
# 6. Prediction API
# ------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get JSON data from request
        data = request.get_json()

        # Check whether JSON was provided
        if data is None:
            return jsonify({
                "error": "No JSON data provided"
            }), 400


        # ----------------------------------------------------
        # Convert JSON to DataFrame
        # ----------------------------------------------------

        # Expected format:
        #
        # [
        #     {
        #         "Pregnancies": 2,
        #         "Glucose": 115.86,
        #         ...
        #     }
        # ]

        query_df = pd.DataFrame(data)


        # ----------------------------------------------------
        # Check required columns
        # ----------------------------------------------------

        missing_columns = [
            column
            for column in EXPECTED_COLUMNS
            if column not in query_df.columns
        ]

        if missing_columns:

            return jsonify({
                "error": "Missing required columns",
                "missing_columns": missing_columns
            }), 400


        # ----------------------------------------------------
        # Select columns in exactly the same order
        # as used during model training
        # ----------------------------------------------------

        query_df = query_df[EXPECTED_COLUMNS]


        # ----------------------------------------------------
        # Check for missing values
        # ----------------------------------------------------

        if query_df.isnull().any().any():

            return jsonify({
                "error": "Input contains missing/null values"
            }), 400


        # ----------------------------------------------------
        # Make prediction
        # ----------------------------------------------------

        prediction = model.predict(query_df)


        # ----------------------------------------------------
        # Get prediction probabilities
        # ----------------------------------------------------

        probability = model.predict_proba(query_df)


        # Probability of diabetes = class 1
        diabetes_probability = probability[:, 1]


        # ----------------------------------------------------
        # Convert prediction into readable result
        # ----------------------------------------------------

        results = []

        for pred, prob in zip(prediction, diabetes_probability):

            if pred == 1:
                result = "Diabetes"
            else:
                result = "No Diabetes"

            results.append({
                "prediction": int(pred),
                "result": result,
                "diabetes_probability": round(float(prob), 4)
            })


        # ----------------------------------------------------
        # Return JSON response
        # ----------------------------------------------------

        return jsonify({
            "results": results
        })


    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400


# ------------------------------------------------------------
# 7. Test route
# ------------------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Diabetes Prediction API is running!",
        "endpoint": "/predict",
        "method": "POST"
    })


# ------------------------------------------------------------
# 8. Configure NGROK
# ------------------------------------------------------------

print("\nStarting ngrok...")

# Kill any existing tunnels
ngrok.kill()


# ------------------------------------------------------------
# Get NGROK authentication token from Colab Secrets
# ------------------------------------------------------------

try:

    NGROK_AUTH_TOKEN = userdata.get("NGROK_AUTH_TOKEN")

    if not NGROK_AUTH_TOKEN:

        raise ValueError("NGROK_AUTH_TOKEN is empty")

    ngrok.set_auth_token(NGROK_AUTH_TOKEN)

    print("NGROK authentication token loaded successfully!")

except Exception as e:

    print("\nERROR: NGROK_AUTH_TOKEN was not found.")
    print("Go to Colab -> Secrets (🔑)")
    print("Create a secret named: NGROK_AUTH_TOKEN")
    print("Add your ngrok authentication token.")
    print("\nError:", e)

    raise


# ------------------------------------------------------------
# 9. Create public ngrok URL
# ------------------------------------------------------------

PORT = 5000

public_url = ngrok.connect(PORT).public_url

print("\n==============================================")
print("      DIABETES FLASK API STARTED")
print("==============================================")

print("\nPublic URL:")
print(public_url)

print("\nPrediction Endpoint:")
print(public_url + "/predict")

print("\nHealth Check:")
print(public_url + "/")

print("\n==============================================")
print("Waiting for requests...")
print("Stop the cell to shut down the API.")
print("==============================================\n")


# ------------------------------------------------------------
# 10. Start Flask server
# ------------------------------------------------------------

app.run(
    host="0.0.0.0",
    port=PORT,
    debug=False,
    use_reloader=False
)
