import os
import numpy as np
import pandas as pd

np.random.seed(42)
os.makedirs("data", exist_ok=True)
n = 3000

def rchoice(options, p=None, size=n):
    return np.random.choice(options, size=size, p=p)

df = pd.DataFrame({
    "customer_id": [f"C{100000+i}" for i in range(n)],
    "gender": rchoice(["Male","Female"]),
    "age": np.random.randint(18, 76, n),
    "tenure_months": np.random.randint(1, 73, n),
    "contract_type": rchoice(["Month-to-month","One-year","Two-year"], [0.6,0.25,0.15]),
    "internet_service": rchoice(["DSL","Fiber","None"], [0.4,0.5,0.1]),
    "payment_method": rchoice(["Credit card","Bank transfer","PayPal"], [0.4,0.4,0.2]),
    "has_tech_support": np.random.binomial(1, 0.5, n),
    "has_streaming": np.random.binomial(1, 0.6, n),
})

monthly = np.round(np.random.normal(65, 15, n), 2)
monthly = np.clip(monthly, 20, 130)
df["monthly_charges"] = monthly
df["total_charges"] = np.round(df["monthly_charges"] * df["tenure_months"], 2)

prob = (
    0.22
    + 0.28 * (df["contract_type"]=="Month-to-month").astype(int)
    - 0.18 * (df["contract_type"]=="Two-year").astype(int)
    + 0.12 * (df["has_tech_support"]==0).astype(int)
    + 0.05 * (df["has_streaming"]==0).astype(int)
    + 0.012 * (df["monthly_charges"]>90).astype(int)
    - 0.012 * (df["tenure_months"]>36).astype(int)
)
prob = np.clip(prob, 0.05, 0.8)
df["churn"] = np.random.binomial(1, prob)

df.to_csv("data/churn_clean.csv", index=False)
print("✅ churn_clean.csv generated successfully.")
