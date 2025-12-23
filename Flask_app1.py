from flask import Flask, render_template, request
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model and preprocessor
model = joblib.load("Holiday_package_model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    prob = None
    confidence = None
    chart_path = None

    if request.method == "POST":
        # Get form data
        input_data = pd.DataFrame({
            "Age": [int(request.form["Age"])],
            "TypeofContact": [request.form["TypeofContact"]],
            "CityTier": [int(request.form["CityTier"])],
            "DurationOfPitch": [int(request.form["DurationOfPitch"])],
            "Occupation": [request.form["Occupation"]],
            "Gender": [request.form["Gender"]],
            "NumberOfFollowups": [int(request.form["NumberOfFollowups"])],
            "ProductPitched": [request.form["ProductPitched"]],
            "PreferredPropertyStar": [int(request.form["PreferredPropertyStar"])],
            "MaritalStatus": [request.form["MaritalStatus"]],
            "NumberOfTrips": [int(request.form["NumberOfTrips"])],
            "Passport": [int(request.form["Passport"])],
            "PitchSatisfactionScore": [int(request.form["PitchSatisfactionScore"])],
            "OwnCar": [int(request.form["OwnCar"])],
            "Designation": [request.form["Designation"]],
            "MonthlyIncome": [int(request.form["MonthlyIncome"])],
            "TotalVisiting": [int(request.form["TotalVisiting"])]
        })

        # Transform
        X_processed = preprocessor.transform(input_data)

        # Predict
        pred = model.predict(X_processed)[0]
        prediction = "WILL BE TAKEN ✅" if pred == 1 else "WILL NOT BE TAKEN ❌"

        # Probability
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_processed)[0][1]
            confidence = round(prob * 100, 2)

            # Pie Chart
            fig, ax = plt.subplots()
            ax.pie(
                [prob, 1 - prob],
                labels=["Will Take", "Will Not Take"],
                autopct="%1.1f%%",
                startangle=90
            )
            ax.axis("equal")

            chart_path = "static/pie.png"
            plt.savefig(chart_path)
            plt.close()

    return render_template(
        "index.html",
        prediction=prediction,
        prob=prob,
        confidence=confidence,
        chart_path=chart_path
    )

if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(debug=True)
