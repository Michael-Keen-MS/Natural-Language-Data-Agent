"""
Generate synthetic sales data for the Natural Language Data Agent demo.
Produces 500 rows of realistic sales records spanning 13 months.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

N = 500

# --- Date range: last 13 months so Q/Q and month-over-month queries work ---
end_date = datetime(2026, 4, 30)
start_date = datetime(2025, 3, 1)
date_range = (end_date - start_date).days
dates = [start_date + timedelta(days=int(d)) for d in np.random.randint(0, date_range, N)]

regions = ["Northeast", "Southeast", "Midwest", "West", "Southwest"]
sales_reps = [
    "Jordan Mitchell", "Sam Rivera", "Alex Chen",
    "Taylor Brooks", "Morgan Lee", "Casey Williams",
    "Drew Thompson", "Jamie Patel"
]
categories = ["Electronics", "Furniture", "Office Supplies", "Software", "Services"]
products = {
    "Electronics":      ["Laptop Pro 15", "Wireless Headset", "4K Monitor", "Smart Hub", "Tablet X"],
    "Furniture":        ["Ergonomic Chair", "Standing Desk", "Bookshelf Unit", "Conference Table", "Filing Cabinet"],
    "Office Supplies":  ["Printer Paper (case)", "Ink Cartridge Set", "Label Maker", "Planner Bundle", "Whiteboard Kit"],
    "Software":         ["CRM Suite (annual)", "Analytics Platform", "Security Bundle", "ERP Module", "Collab Tools"],
    "Services":         ["Onboarding Package", "Training Workshop", "Managed Support (mo.)", "Consulting Day Rate", "Audit Service"],
}
customer_segments = ["Enterprise", "Mid-Market", "SMB", "Government", "Nonprofit"]

# Build rows
rows = []
for i in range(N):
    category = np.random.choice(categories)
    product  = np.random.choice(products[category])
    region   = np.random.choice(regions)
    rep      = np.random.choice(sales_reps)
    segment  = np.random.choice(customer_segments, p=[0.25, 0.30, 0.30, 0.10, 0.05])

    # Price varies by category
    price_ranges = {
        "Electronics":     (200, 2500),
        "Furniture":       (150, 1800),
        "Office Supplies": (15,  300),
        "Software":        (500, 5000),
        "Services":        (800, 8000),
    }
    lo, hi = price_ranges[category]
    unit_price = round(np.random.uniform(lo, hi), 2)
    quantity   = int(np.random.choice([1, 1, 1, 2, 2, 3, 5, 10], p=[0.35, 0.25, 0.15, 0.10, 0.07, 0.04, 0.03, 0.01]))

    # Enterprise gets bigger discounts; SMB gets smaller
    discount_map = {"Enterprise": (0.05, 0.30), "Mid-Market": (0.02, 0.20),
                    "SMB": (0.00, 0.10), "Government": (0.05, 0.15), "Nonprofit": (0.10, 0.25)}
    d_lo, d_hi = discount_map[segment]
    discount_pct = round(np.random.uniform(d_lo, d_hi), 4)

    revenue = round(unit_price * quantity * (1 - discount_pct), 2)

    # Return probability influenced by category and discount
    base_return = {"Electronics": 0.18, "Furniture": 0.14, "Office Supplies": 0.05,
                   "Software": 0.08, "Services": 0.04}
    return_prob = base_return[category] + discount_pct * 0.1
    returned = bool(np.random.random() < return_prob)

    rows.append({
        "order_id":         f"ORD-{10000 + i}",
        "date":             dates[i].strftime("%Y-%m-%d"),
        "region":           region,
        "sales_rep":        rep,
        "product_category": category,
        "product_name":     product,
        "quantity":         quantity,
        "unit_price":       unit_price,
        "revenue":          revenue,
        "discount_pct":     discount_pct,
        "customer_segment": segment,
        "returned":         returned,
    })

df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

out_path = os.path.join(os.path.dirname(__file__), "data", "sales_data.csv")
df.to_csv(out_path, index=False)
print(f"Generated {len(df)} rows -> {out_path}")
print(df.head(3).to_string())
