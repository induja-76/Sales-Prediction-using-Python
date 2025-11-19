# ----------------------------------------------------------
# 💼 CodeAlpha Internship Task 4: Sales Prediction
# ----------------------------------------------------------

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Step 2: Load Dataset
# Download dataset from: https://www.kaggle.com/datasets/bumba5341/advertisingcsv
data = pd.read_csv("advertising.csv")

# Step 3: View First Few Rows
print("📊 First 5 Rows of Dataset:")
print(data.head())

# Step 4: Check Info
print("\n🔍 Dataset Info:")
print(data.info())

# Step 5: Check Missing Values
print("\n❓ Missing Values:")
print(data.isnull().sum())

# Step 6: Data Visualization
plt.figure(figsize=(6,4))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Between Advertising Channels")
plt.show()

# Step 7: Split Data
X = data[['TV', 'Radio', 'Newspaper']]   # Independent variables
y = data['Sales']                        # Target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Train Model (Linear Regression)
model = LinearRegression()
model.fit(X_train, y_train)

# Step 9: Predict Sales
y_pred = model.predict(X_test)

# Step 10: Evaluate Model
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\n✅ Model Evaluation:")
print("R2 Score:", round(r2, 3))
print("Mean Squared Error:", round(mse, 3))

# Step 11: Visualize Actual vs Predicted Sales
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, color='purple')
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

# Step 12: Predict for Custom Input
# Example: TV=150, Radio=20, Newspaper=10
new_data = pd.DataFrame({'TV':[150], 'Radio':[20], 'Newspaper':[10]})
predicted_sales = model.predict(new_data)

print(f"\n📈 Predicted Sales for input {new_data.values.tolist()} is: {predicted_sales[0]:.2f}")
