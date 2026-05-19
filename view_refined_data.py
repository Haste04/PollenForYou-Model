import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("--- Loading Raw Dataset ---")
df = pd.read_csv("PollenForYou_Data.csv")

print("--- Refining Data (Cleaning & Feature Engineering) ---")

# 1. Clean the Price column
df['Price'] = df['Price'].astype(str).str.replace(r'[^\d.]', '', regex=True)
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df['Price'] = df['Price'].fillna(df['Price'].median())

# 2. Extract Date numerical features
df['Delivery Date'] = pd.to_datetime(df['Delivery Date'])
df['Month'] = df['Delivery Date'].dt.month
df['DayOfWeek'] = df['Delivery Date'].dt.dayofweek
df['Day'] = df['Delivery Date'].dt.day

# 3. FIX: Convert Delivery Time string to a 24-Hour numerical feature
df['Delivery Time Obj'] = pd.to_datetime(df['Delivery Time'], format='%I:%M %p', errors='coerce')
# Calculate hour + fraction of hour (e.g., 1:30 PM -> 13.5)
df['Delivery_Hour'] = df['Delivery Time Obj'].dt.hour + (df['Delivery Time Obj'].dt.minute / 60.0)
# Fill any missing/broken times with the median delivery hour
df['Delivery_Hour'] = df['Delivery_Hour'].fillna(df['Delivery_Hour'].median())

# 4. Clean up text columns
df['Item'] = df['Item'].str.strip()
df['Coffee / Non-Coffee'] = df['Coffee / Non-Coffee'].str.strip()
df['Pet Bottle'] = df['Pet Bottle'].str.strip()

# 5. Save the updated refined data
refined_columns = [
    'Delivery Date', 'Month', 'DayOfWeek', 'Day', 
    'Delivery Time', 'Delivery_Hour', 'Item', 
    'Coffee / Non-Coffee', 'Pet Bottle', 'Price'
]
df_refined = df[refined_columns]
df_refined.to_csv("PollenForYou_Refined_Data.csv", index=False)
print("🎉 Success! 'PollenForYou_Refined_Data.csv' updated with Delivery_Hour.")

print("\n--- Generating Visualizations & Graphs ---")
# Set a clean plot style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 5))

# Graph 1: Distribution of Delivery Hours
plt.subplot(1, 2, 1)
sns.histplot(df_refined['Delivery_Hour'], bins=12, kde=True, color='skyblue')
plt.title('Peak Order Delivery Times (24-Hour Format)')
plt.xlabel('Hour of Day (e.g., 13 = 1 PM)')
plt.ylabel('Number of Orders')

# Graph 2: Price Distribution by Item Type
plt.subplot(1, 2, 2)
sns.boxplot(data=df_refined, x='Price', y='Item', palette='Set2')
plt.title('Price Range Variations by Item Category')
plt.xlabel('Price (PHP)')

plt.tight_layout()
print("📊 Displaying graphs now... (Close the chart window to finish the script)")
plt.show()