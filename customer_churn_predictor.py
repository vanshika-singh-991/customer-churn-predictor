"""Day 03 — Customer Churn Predictor 📉

Pandas + Scikit-learn se telecom customer churn prediction —
Logistic Regression (classification), Day 2 ke regression se ek kadam aage.

Dataset: 300 synthetic telecom customers (seed 42, reproducible).
Features: tenure (months), monthly_charges, contract type,
internet service, tech support, senior citizen.
Target: churned (1 = customer left, 0 = stayed).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

np.random.seed(42)
N = 300

tenure = np.random.randint(1, 73, N)
monthly_charges = np.round(np.random.uniform(20, 120, N), 2)
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.5, 0.3, 0.2])
internet = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.2])
tech_support = np.random.choice(["Yes", "No"], N, p=[0.4, 0.6])
senior = np.random.choice([0, 1], N, p=[0.8, 0.2])

# Churn probability: short tenure, month-to-month, fiber + high charges,
# and no tech support push churn up; long tenure pulls it down.
logit = (-0.9 - 0.03 * tenure + 0.012 * monthly_charges
         + 0.9 * (contract == "Month-to-month")
         + 0.5 * (internet == "Fiber optic")
         + 0.6 * (tech_support == "No") + 0.3 * senior)
prob = 1 / (1 + np.exp(-logit))
churned = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    "tenure_months": tenure,
    "monthly_charges": monthly_charges,
    "contract": contract,
    "internet_service": internet,
    "tech_support": tech_support,
    "senior_citizen": senior,
    "churned": churned,
})
df.to_csv("data/customers.csv", index=False)

print(f"Customers: {len(df)} | Churn rate: {df['churned'].mean()*100:.1f}%")
print("\nChurn rate by contract:")
print(df.groupby("contract")["churned"].mean().round(3))
print("\nChurn rate by tech support:")
print(df.groupby("tech_support")["churned"].mean().round(3))

X = pd.get_dummies(df.drop(columns=["churned"]), columns=[
    "contract", "internet_service", "tech_support"], drop_first=True)
y = df["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
print(f"\nAccuracy: {acc:.3f} | Precision: {prec:.3f} | "
      f"Recall: {rec:.3f} | F1: {f1:.3f}")
print("\n" + classification_report(y_test, y_pred, zero_division=0))

# Example: 6-month, month-to-month, fiber, no tech support, Rs 85/month
example = pd.DataFrame([{
    "tenure_months": 6, "monthly_charges": 85.0,
    "contract": "Month-to-month", "internet_service": "Fiber optic",
    "tech_support": "No", "senior_citizen": 0}])
ex = pd.get_dummies(example, columns=[
    "contract", "internet_service", "tech_support"], drop_first=True)
ex = ex.reindex(columns=X.columns, fill_value=0)
ex_prob = model.predict_proba(scaler.transform(ex))[0][1]
print(f"Example — 6-month month-to-month fiber customer, no tech support: "
      f"churn probability {ex_prob*100:.0f}%")

pd.DataFrame({"actual": y_test.values, "predicted": y_pred}).to_csv(
    "predictions.csv", index=False)

# Chart 1: confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Churned"],
            yticklabels=["Stayed", "Churned"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Confusion Matrix — Churn Prediction (test set)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# Chart 2: churn rate by contract
rates = df.groupby("contract")["churned"].mean() * 100
order = ["Month-to-month", "One year", "Two year"]
plt.figure(figsize=(7, 5))
sns.barplot(x=[c for c in order], y=[rates[c] for c in order], hue=[c for c in order],
            palette=["#e76f51", "#f4a261", "#2a9d8f"], legend=False)
plt.ylabel("Churn rate (%)"); plt.xlabel("Contract type")
plt.title("Churn rate by contract — month-to-month customers leave most")
for i, c in enumerate(order):
    plt.text(i, rates[c] + 1, f"{rates[c]:.0f}%", ha="center", fontweight="bold")
plt.tight_layout(); plt.savefig("churn_by_contract.png", dpi=150); plt.close()

print("\nSaved: confusion_matrix.png, churn_by_contract.png, predictions.csv")
