import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
data = pd.read_csv('data/loan_data.csv')

# 🔄 Convert text data to numbers
data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})
data['Married'] = data['Married'].map({'Yes': 1, 'No': 0})
data['Education'] = data['Education'].map({'Graduate': 1, 'Not Graduate': 0})
data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

# 🧹 Clean data (optional but helpful)
data = data.dropna()  # Removes rows with missing values

# 📊 Select features and target
X = data[['Gender', 'Married', 'Education', 'ApplicantIncome', 'LoanAmount', 'Credit_History']]
y = data['Loan_Status']

# 🎓 Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🤖 Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# 💾 Save the trained model
joblib.dump(model, 'loan_model.pkl')
print("✅ Model saved as loan_model.pkl")
