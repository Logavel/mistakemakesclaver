from flask import Flask, render_template_string, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load and prepare model (retrained here for simplicity)
data = pd.read_csv('data/loan_data.csv')
label_cols = ['Gender', 'Married', 'Education', 'Loan_Status']
encoder = LabelEncoder()
for col in label_cols:
    data[col] = encoder.fit_transform(data[col])

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']
model = RandomForestClassifier()
model.fit(X, y)

# HTML Template
html = '''
<!doctype html>
<title>Loan Approval Prediction</title>
<h2>AI Loan Approval Form</h2>
<form method=post>
  Gender: <select name=Gender>
    <option value=1>Male</option>
    <option value=0>Female</option>
  </select><br><br>
  Married: <select name=Married>
    <option value=1>Yes</option>
    <option value=0>No</option>
  </select><br><br>
  Education: <select name=Education>
    <option value=1>Graduate</option>
    <option value=0>Not Graduate</option>
  </select><br><br>
  Applicant Income: <input type=number name=ApplicantIncome><br><br>
  Loan Amount: <input type=number name=LoanAmount><br><br>
  Credit History (1 or 0): <input type=number name=Credit_History><br><br>
  <input type=submit value=Predict>
</form>

{% if prediction %}
  <h3>Prediction: {{ prediction }}</h3>
{% endif %}
'''

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        try:
            input_data = pd.DataFrame([{
                'Gender': int(request.form['Gender']),
                'Married': int(request.form['Married']),
                'Education': int(request.form['Education']),
                'ApplicantIncome': int(request.form['ApplicantIncome']),
                'LoanAmount': int(request.form['LoanAmount']),
                'Credit_History': int(request.form['Credit_History']),
            }])
            result = model.predict(input_data)[0]
            prediction = "Approved ✅" if result == 1 else "Rejected ❌"
        except:
            prediction = "Error in input. Please enter valid numbers."

    return render_template_string(html, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)