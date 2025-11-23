import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load the dataset using the FULL PATH (r stands for raw string to handle backslashes)
# This forces Python to look exactly at this specific location on your computer.
file_path = r"C:\Users\Adit\OneDrive\Desktop\R Programming CODES\GLIMS project\Ethical_Hiring_Project\ElevateBank_Dataset.csv"

try:
    df = pd.read_csv(file_path)
    print("✅ Success! File found and loaded.")
except FileNotFoundError:
    print("❌ ERROR: File still not found.")
    print(f"Python looked here: {file_path}")
    print("Please check: Is the file name exactly 'ElevateBank_Dataset.csv' or maybe 'ElevateBank_Dataset.csv.txt'?")
    exit()

# 2. Define Features (X) and Target (y)
# CRITICAL ETHICAL STEP: Dropping Gender, Tier, and Gaps
X = df[['Years_Experience', 'Technical_Score', 'Communication_Score']]

# Create a "Fair Target" for training logic
df['Fair_Hiring_Target'] = ((df['Technical_Score'] + df['Communication_Score']) / 2 > 60).astype(int)
y = df['Fair_Hiring_Target']

# 3. Train the Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 4. Save the model
joblib.dump(model, 'ethical_hiring_model.pkl')

print("✅ Model trained and saved as 'ethical_hiring_model.pkl'")