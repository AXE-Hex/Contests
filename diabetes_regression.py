import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

# تحميل البيانات وتقسيمها
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# توحيد المقياس (Scaling) لموديل SVR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# تعريف الموديلات
models = {
    "SVR": SVR(),
    "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
    "Linear Regression": LinearRegression(),
}

# التدريب وحساب المقاييس
results = []
for name, model in models.items():
    if name == "SVR":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    results.append({
        "Model": name,
        "R2 Score": round(r2_score(y_test, preds), 4),
        "MSE": round(mean_squared_error(y_test, preds), 2),
        "MAE": round(mean_absolute_error(y_test, preds), 2),
    })

# عرض النتائج
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))
