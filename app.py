from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

model = joblib.load("model/decision_tree.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    income = float(request.form["income"])
    age = int(request.form["age"])
    credit_score = float(request.form["credit_score"])
    loan_amount = float(request.form["loan_amount"])

    Loan_prediction = model.predict([[income, age, credit_score, loan_amount]])

    if Loan_prediction[0] == 1:
        result = "Loan Approved"
    else:
        result = "Loan Rejected"

    return render_template("index.html", prediction_text=result, Age=age, Income=income,  Loan_Amount=loan_amount, Credit_Score=credit_score)


if __name__ == "__main__":
    app.run(host='0.0.0.0',port=5000)