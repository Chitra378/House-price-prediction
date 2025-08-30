from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    final_result = None  # ensure it's defined for all cases
    if request.method == "POST":
        try:
            sqft = float(request.form["sqft"])
            bedrooms = float(request.form["bedrooms"])
            bathrooms = float(request.form["bathrooms"])
            floors = float(request.form["floors"])

            # Pad with zeros if model expects more features
            input_data = np.zeros((1, model.coef_.shape[0]))
            input_data[0, 0] = sqft
            input_data[0, 1] = bedrooms
            input_data[0, 2] = bathrooms
            input_data[0, 3] = floors

            scaled_input = scaler.transform(input_data)
            prediction = model.predict(scaled_input)[0]
            mod_result = prediction % 20
            raw_result = prediction / mod_result if mod_result != 0 else 0

            final_result = str(int(abs(raw_result))).zfill(7)[:7]

        except Exception as e:
            final_result = f"Error: {str(e)}"

    return render_template("index.html", prediction=final_result)

if __name__ == "__main__":
    app.run(debug=True)
