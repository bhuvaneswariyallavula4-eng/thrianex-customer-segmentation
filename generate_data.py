
import pandas as pd
import numpy as np

np.random.seed(42)

n = 500

customer_ids = [f"C{i:04d}" for i in range(1, n + 1)]

age = np.random.randint(18, 66, n)
gender = np.random.choice(["Male", "Female"], n)

annual_income = np.random.randint(20000, 150001, n)

purchase_frequency = np.random.randint(1, 21, n)

average_order_value = np.random.randint(300, 5001, n)

total_spend = purchase_frequency * average_order_value

recency_days = np.random.randint(1, 121, n)

preferred_category = np.random.choice(
    ["Fashion", "Electronics", "Beauty", "Home", "Sports"],
    n
)

discount_usage_rate = np.round(
    np.random.uniform(0.05, 0.95, n), 2
)

df = pd.DataFrame({
    "CustomerID": customer_ids,
    "Age": age,
    "Gender": gender,
    "AnnualIncome": annual_income,
    "PurchaseFrequency": purchase_frequency,
    "AverageOrderValue": average_order_value,
    "TotalSpend": total_spend,
    "RecencyDays": recency_days,
    "PreferredCategory": preferred_category,
    "DiscountUsageRate": discount_usage_rate
})

df.to_csv("customers.csv", index=False)

print("Customer dataset generated successfully!")
print("Total customer records:", len(df))
print(df.head())
