import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("--- Step 1: Loading Dataset ---")
df = pd.read_csv("PollenForYou_Data.csv")

# Clean target variable (Force text format to numeric format first)
df['Price'] = df['Price'].astype(str).str.replace(r'[^\d.]', '', regex=True)
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df['Price'] = df['Price'].fillna(df['Price'].median())

print("--- Step 2: Feature Engineering (Dates & Times) ---")
# Convert delivery dates to numerical components
df['Delivery Date'] = pd.to_datetime(df['Delivery Date'])
df['Month'] = df['Delivery Date'].dt.month
df['DayOfWeek'] = df['Delivery Date'].dt.dayofweek
df['Day'] = df['Delivery Date'].dt.day

# Clean up text columns
df['Item'] = df['Item'].str.strip()
df['Coffee / Non-Coffee'] = df['Coffee / Non-Coffee'].str.strip()
df['Pet Bottle'] = df['Pet Bottle'].str.strip()

print("--- Step 3: One-Hot Encoding Text Categories ---")
# Select the columns we want our AI to learn from
feature_columns = ['Month', 'DayOfWeek', 'Day', 'Item', 'Coffee / Non-Coffee', 'Pet Bottle']
X_raw = df[feature_columns]

# Convert strings like "Spanish Latte" or "Yes/No" into columns of 0s and 1s
X = pd.get_dummies(X_raw, columns=['Item', 'Coffee / Non-Coffee', 'Pet Bottle'])
y = df['Price']

print(f"Total input features for ML model after encoding: {X.shape[1]}")

print("--- Step 4: Splitting Data (80% Train, 20% Test) ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("--- Step 5: Training Random Forest Regressor ---")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("--- Step 6: Evaluating Model Performance ---")
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: PHP {mae:.2f}")
print(f"Model R2 Score (Accuracy Metric): {r2 * 100:.2f}%")

print("--- Step 7: Saving Model & Feature Structure ---")
# Save the model itself
joblib.dump(model, 'pollen_price_model.pkl')
# Save the column names so our backend knows the exact order of 0s and 1s later
joblib.dump(X.columns.tolist(), 'model_features.pkl')

print("\n🎉 SUCCESS! Your 'pollen_price_model.pkl' has been built and saved!")