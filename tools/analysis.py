"""
Internal data analysis: inventory health, sales velocity, stockout prediction.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ─────────────────────────────────────────
# Inventory Analysis
# ─────────────────────────────────────────

def assess_inventory_health(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate inventory health for each product.
    Adds: status, days_of_supply estimate, urgency_level.
    """
    df = inventory_df.copy()

    def health_status(row):
        if row["stock_level"] <= 0:
            return "OUT_OF_STOCK"
        elif row["stock_level"] < row["reorder_point"] * 0.5:
            return "CRITICAL"
        elif row["stock_level"] < row["reorder_point"]:
            return "LOW"
        elif row["stock_level"] > row["reorder_point"] * 5:
            return "OVERSTOCKED"
        else:
            return "HEALTHY"

    df["inventory_status"] = df.apply(health_status, axis=1)

    urgency_map = {
        "OUT_OF_STOCK": 5,
        "CRITICAL": 4,
        "LOW": 3,
        "HEALTHY": 1,
        "OVERSTOCKED": 2,
    }
    df["urgency_score"] = df["inventory_status"].map(urgency_map)

    # Days since last restock
    df["last_restock_date"] = pd.to_datetime(df["last_restock_date"])
    df["days_since_restock"] = (
        datetime.now() - df["last_restock_date"]
    ).dt.days

    return df


def predict_stockouts(
    inventory_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    horizon_days: int = 14,
) -> pd.DataFrame:
    """
    Predict which products will stock out within horizon_days.
    Uses average daily sales velocity to estimate.
    """
    # Calculate avg daily sales per product
    sales_df = sales_df.copy()
    sales_df["date"] = pd.to_datetime(sales_df["date"])
    date_range = (sales_df["date"].max() - sales_df["date"].min()).days + 1

    daily_velocity = (
        sales_df.groupby("product_id")["units_sold"]
        .sum()
        .div(date_range)
        .reset_index()
        .rename(columns={"units_sold": "daily_velocity"})
    )

    merged = inventory_df.merge(daily_velocity, on="product_id", how="left")
    merged["daily_velocity"] = merged["daily_velocity"].fillna(0.1)  # min floor

    # Days of supply remaining
    merged["days_of_supply"] = (
        merged["stock_level"] / merged["daily_velocity"]
    ).round(1)

    merged["stockout_risk"] = merged["days_of_supply"] < horizon_days
    merged["units_needed"] = (
        (merged["daily_velocity"] * (horizon_days + merged["lead_time_days"]))
        - merged["stock_level"]
    ).clip(lower=0).round(0).astype(int)

    return merged.sort_values("days_of_supply")


# ─────────────────────────────────────────
# Sales Analysis
# ─────────────────────────────────────────

def calculate_sales_velocity(sales_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate sales metrics per product:
    - total_units, total_revenue, avg_daily_units, trend (recent vs older)
    """
    df = sales_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    midpoint = df["date"].min() + (df["date"].max() - df["date"].min()) / 2

    early = df[df["date"] <= midpoint]
    recent = df[df["date"] > midpoint]

    early_days = max((midpoint - df["date"].min()).days, 1)
    recent_days = max((df["date"].max() - midpoint).days, 1)

    total = (
        df.groupby("product_id")
        .agg(
            title=("title", "first"),
            total_units=("units_sold", "sum"),
            total_revenue=("revenue", "sum"),
        )
        .reset_index()
    )

    early_vel = (
        early.groupby("product_id")["units_sold"].sum().div(early_days)
    ).rename("early_velocity")

    recent_vel = (
        recent.groupby("product_id")["units_sold"].sum().div(recent_days)
    ).rename("recent_velocity")

    velocity = pd.concat([early_vel, recent_vel], axis=1).reset_index()
    velocity["trend_pct"] = (
        (velocity["recent_velocity"] - velocity["early_velocity"])
        / velocity["early_velocity"].replace(0, np.nan) * 100
    ).round(1)

    merged = total.merge(velocity, on="product_id", how="left")

    date_range = (df["date"].max() - df["date"].min()).days + 1
    merged["avg_daily_units"] = (merged["total_units"] / date_range).round(2)

    return merged.sort_values("total_revenue", ascending=False)


# ─────────────────────────────────────────
# Pricing Analysis
# ─────────────────────────────────────────

def calculate_pricing_metrics(products_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute margin, margin percent, and flag margin breaches.
    """
    df = products_df.copy()
    df["gross_margin"] = df["selling_price"] - df["cost_price"]
    df["margin_pct"] = (df["gross_margin"] / df["selling_price"] * 100).round(1)
    df["margin_ok"] = df["margin_pct"] >= 25.0  # 25% minimum target
    df["min_viable_price"] = (df["cost_price"] / 0.75).round(2)  # 25% margin floor
    return df


def generate_pricing_recommendations(
    products_df: pd.DataFrame,
    competitor_matched_df: pd.DataFrame,
    inventory_analysis_df: pd.DataFrame,
    sales_velocity_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine all data sources to generate prioritised pricing recommendations.
    Rules:
      - Stay within 10% of competitor where possible
      - Maintain 25% minimum margin
      - Overstock → consider price reduction
      - Low stock + high velocity → can hold or raise price slightly
    """
    df = competitor_matched_df.copy()
    df = calculate_pricing_metrics(df)

    # Merge inventory and sales
    inv = inventory_analysis_df[
        ["product_id", "inventory_status", "urgency_score", "days_of_supply",
         "stockout_risk", "units_needed"]
    ]
    sal = sales_velocity_df[
        ["product_id", "avg_daily_units", "trend_pct", "total_revenue"]
    ]
    df = df.merge(inv, on="product_id", how="left")
    df = df.merge(sal, on="product_id", how="left")

    recommendations = []
    for _, row in df.iterrows():
        rec = {"product_id": row["product_id"], "title": row["title"]}
        rec["current_price"] = row["selling_price"]
        rec["cost_price"] = row["cost_price"]
        rec["margin_pct"] = row["margin_pct"]
        rec["competitor_price"] = row.get("competitor_price")
        rec["price_diff_pct"] = row.get("price_diff_pct")
        rec["inventory_status"] = row.get("inventory_status", "UNKNOWN")

        # Default: no change
        suggested = row["selling_price"]
        actions = []
        priority = "LOW"

        comp_price = row.get("competitor_price")
        min_price = row["min_viable_price"]

        if pd.notna(comp_price):
            diff_pct = row.get("price_diff_pct", 0)

            if diff_pct > 10:
                # We're too expensive vs competitor
                new_price = max(min_price, round(comp_price * 1.05, 2))
                suggested = new_price
                actions.append(f"Overpriced by {diff_pct:.1f}% vs competitor → reduce to £{new_price:.2f}")
                priority = "HIGH"

            elif diff_pct < -10:
                # We're cheaper than competitor — could raise margin
                new_price = round(min(comp_price * 0.97, row["selling_price"] * 1.05), 2)
                if new_price > min_price:
                    suggested = new_price
                    actions.append(f"Underpriced by {abs(diff_pct):.1f}% vs competitor → increase to £{new_price:.2f}")
                    priority = "MEDIUM"

        # Inventory modifiers
        inv_status = row.get("inventory_status", "HEALTHY")
        if inv_status == "OVERSTOCKED":
            clearance = max(min_price, round(suggested * 0.93, 2))
            suggested = clearance
            actions.append(f"Overstocked → apply 7% clearance discount → £{clearance:.2f}")
            priority = "MEDIUM" if priority == "LOW" else priority

        if inv_status in ("CRITICAL", "OUT_OF_STOCK"):
            actions.append("⚠️ Critical stock — trigger reorder immediately")
            priority = "HIGH"

        if row.get("stockout_risk"):
            actions.append(f"⚠️ Stockout risk in {row.get('days_of_supply', '?'):.1f} days")
            priority = "HIGH"

        # Margin check on final suggested price
        final_margin = (suggested - row["cost_price"]) / suggested * 100
        if final_margin < 25:
            suggested = min_price
            actions.append(f"Price adjusted to maintain 25% margin floor → £{min_price:.2f}")
            priority = "HIGH"

        rec["suggested_price"] = round(suggested, 2)
        rec["expected_margin_pct"] = round(
            (suggested - row["cost_price"]) / suggested * 100, 1
        )
        rec["action"] = "; ".join(actions) if actions else "No change needed"
        rec["priority"] = priority

        recommendations.append(rec)

    recs_df = pd.DataFrame(recommendations)
    priority_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    recs_df["_sort"] = recs_df["priority"].map(priority_order)
    return recs_df.sort_values("_sort").drop(columns="_sort")
