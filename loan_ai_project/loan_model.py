import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
data = pd.read_csv('data/loan_data.csv')

# Step 2: Encode categorical columns
label_cols = ['Gender', 'Married', 'Education', 'Loan_Status']
encoder = LabelEncoder()
for col in label_cols:
    data[col] = encoder.fit_transform(data[col])

# Step 3: Split into features and target
X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("✅ Model trained successfully!")
print("🔍 Accuracy:", round(accuracy * 100, 2), "%")

# Step 7: Try a sample prediction
sample = pd.DataFrame([{
    "Gender": 1,             # 1 = Male, 0 = Female
    "Married": 1,            # 1 = Yes, 0 = No
    "Education": 1,          # 1 = Graduate, 0 = Not Graduate
    "ApplicantIncome": 4500,
    "LoanAmount": 160,
    "Credit_History": 1
}])

prediction = model.predict(sample)
print("🤖 Prediction for sample:", "Approved ✅" if prediction[0] == 1 else "Rejected ❌")
# Save the trained model
joblib.dump(model, 'loan_model.pkl')
print("✅ Model saved as loan_model.pkl")