"""
Generate a synthetic 1000-row sales dataset for demo purposes.
Run once:  python generate_sample_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 1000

# Customers
customer_ids = [f"CUST-{i:04d}" for i in range(1, 201)]
customer_names = [
    "Alice Johnson", "Bob Smith", "Carol Williams", "David Brown", "Eva Davis",
    "Frank Miller", "Grace Wilson", "Henry Moore", "Irene Taylor", "Jack Anderson",
    "Karen Thomas", "Leo Jackson", "Maria White", "Nathan Harris", "Olivia Martin",
    "Peter Garcia", "Quinn Martinez", "Rachel Robinson", "Sam Clark", "Tina Rodriguez",
] * 10  # 200 names

# Products
products = {
    "Technology": {
        "sub_cats": ["Phones", "Laptops", "Tablets", "Accessories", "Monitors"],
        "items": [
            "iPhone 15", "Galaxy S24", "MacBook Pro", "Dell XPS 15", "iPad Air",
            "Surface Pro", "AirPods Pro", "USB-C Hub", "LG Monitor 27\"", "Logitech Mouse",
        ],
        "price_range": (49, 2499),
    },
    "Furniture": {
        "sub_cats": ["Chairs", "Tables", "Desks", "Bookcases", "Storage"],
        "items": [
            "Ergonomic Chair", "Standing Desk", "Conference Table", "Bookshelf Oak",
            "Filing Cabinet", "L-Shaped Desk", "Gaming Chair", "Coffee Table",
            "Storage Cube", "TV Stand",
        ],
        "price_range": (89, 1299),
    },
    "Office Supplies": {
        "sub_cats": ["Paper", "Binders", "Pens", "Labels", "Storage"],
        "items": [
            "Copy Paper Ream", "3-Ring Binder", "Pilot Pen Set", "Label Maker",
            "Desk Organizer", "Sticky Notes Pack", "Stapler", "Scissors Set",
            "Paper Clips Box", "Highlighter Set",
        ],
        "price_range": (2, 49),
    },
}

regions = ["East", "West", "Central", "South"]
states = {
    "East": ["New York", "Pennsylvania", "Massachusetts", "Connecticut", "Virginia"],
    "West": ["California", "Washington", "Oregon", "Colorado", "Arizona"],
    "Central": ["Illinois", "Ohio", "Michigan", "Minnesota", "Indiana"],
    "South": ["Texas", "Florida", "Georgia", "North Carolina", "Tennessee"],
}
cities = {
    "New York": ["New York City", "Buffalo"],
    "California": ["Los Angeles", "San Francisco", "San Diego"],
    "Texas": ["Houston", "Dallas", "Austin"],
    "Illinois": ["Chicago", "Springfield"],
    "Florida": ["Miami", "Orlando", "Tampa"],
    "Pennsylvania": ["Philadelphia", "Pittsburgh"],
    "Washington": ["Seattle", "Spokane"],
    "Georgia": ["Atlanta", "Savannah"],
    "Ohio": ["Columbus", "Cleveland"],
    "Massachusetts": ["Boston", "Cambridge"],
    "Oregon": ["Portland", "Salem"],
    "Colorado": ["Denver", "Boulder"],
    "Arizona": ["Phoenix", "Tucson"],
    "Michigan": ["Detroit", "Ann Arbor"],
    "Minnesota": ["Minneapolis", "St. Paul"],
    "Indiana": ["Indianapolis"],
    "Connecticut": ["Hartford"],
    "Virginia": ["Richmond", "Arlington"],
    "North Carolina": ["Charlotte", "Raleigh"],
    "Tennessee": ["Nashville", "Memphis"],
}

# Generate rows
rows = []
base_date = pd.Timestamp("2022-01-01")

for i in range(N):
    cat = np.random.choice(list(products.keys()), p=[0.35, 0.30, 0.35])
    info = products[cat]
    sub_cat = np.random.choice(info["sub_cats"])
    product = np.random.choice(info["items"])
    lo, hi = info["price_range"]
    unit_price = round(np.random.uniform(lo, hi), 2)
    quantity = int(np.random.choice(range(1, 15), p=np.array([30,25,15,10,5,4,3,2,2,1,1,1,0.5,0.5])/100))
    discount = np.random.choice([0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    sales = round(quantity * unit_price * (1 - discount), 2)
    profit = round(sales * np.random.uniform(-0.1, 0.45), 2)

    region = np.random.choice(regions)
    state = np.random.choice(states[region])
    city = np.random.choice(cities[state])

    order_date = base_date + pd.Timedelta(days=int(np.random.uniform(0, 730)))
    ship_date = order_date + pd.Timedelta(days=int(np.random.choice([1, 2, 3, 4, 5, 7])))

    cust_idx = np.random.randint(0, 200)

    rows.append({
        "Order_ID": f"ORD-{i+1:05d}",
        "Customer_ID": customer_ids[cust_idx],
        "Customer_Name": customer_names[cust_idx],
        "Product": product,
        "Category": cat,
        "Sub_Category": sub_cat,
        "Region": region,
        "City": city,
        "State": state,
        "Order_Date": order_date.strftime("%Y-%m-%d"),
        "Ship_Date": ship_date.strftime("%Y-%m-%d"),
        "Quantity": quantity,
        "Unit_Price": unit_price,
        "Sales": sales,
        "Discount": discount,
        "Profit": profit,
    })

df = pd.DataFrame(rows)
out = Path(__file__).resolve().parent / "data" / "sample_sales.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"✅ Generated {len(df)} rows → {out}")
