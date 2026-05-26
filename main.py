# ======================
# 1. IMPORTS
# ======================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ======================
# 2. LOAD DATA
# ======================
df = pd.read_csv('data/house_prices.csv')


# ======================
# 3. EDA + CLEANING
# ======================
print(df.head())
print(df.info())
print(df.describe())

print("Missing values:", df.isnull().sum())

# Drop irrelevant columns
df = df.drop(['date', 'id'], axis=1)

# Encode categorical variables
df['waterfront'] = df['waterfront'].map({'n': 0, 'y': 1}).fillna(0)
df['condition'] = df['condition'].map({
    'Poor': 1,
    'Fair': 2,
    'Average': 3,
    'Good': 4,
    'Very Good': 5
}).fillna(0)

# Correlation heatmap
plt.figure(figsize=(10, 8))
sb.heatmap(df.corr(numeric_only=True), cmap='coolwarm', annot=False)
plt.title("Correlation Matrix")
plt.show()


# ======================
# 4. FEATURE ENGINEERING
# ======================
df['total_rooms'] = df['bedrooms'] + df['bathrooms']

# Target (log transform for stability)
y = np.log1p(df['price'])

# Features
X = df[['sqft_living', 'grade', 'sqft_living15', 'total_rooms']]


# ======================
# 5. TRAIN-TEST SPLIT + SCALING
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=45
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ======================
# 6. MODELS
# ======================
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.01)
}

results = {}


# ======================
# 7. TRAINING + EVALUATION
# ======================
for name, model in models.items():

    # Cross-validation
    cv_scores = cross_val_score(
        model,
        X_train_scaled,
        y_train,
        cv=5,
        scoring='r2'
    )

    # Train model
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    # Metrics (log space)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = model.score(X_test_scaled, y_test)

    results[name] = {
        "CV R2 mean": np.mean(cv_scores),
        "CV R2 std": np.std(cv_scores),
        "R2 test": r2,
        "RMSE (log)": rmse,
        "MAE (log)": mae
    }


# ======================
# 8. RESULTS SUMMARY
# ======================
for name, res in results.items():
    print("\n", name)
    for k, v in res.items():
        print(f"{k}: {v}")


# ======================
# 9. BEST MODEL VISUALIZATION
# ======================

best_model = LinearRegression()
best_model.fit(X_train_scaled, y_train)
y_pred = best_model.predict(X_test_scaled)

# Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price (log)")
plt.ylabel("Predicted Price (log)")
plt.title("Actual vs Predicted Prices")
plt.show()

# Residual plot
residuals = y_test - y_pred

plt.scatter(y_pred, residuals)
plt.axhline(0, color='red')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()