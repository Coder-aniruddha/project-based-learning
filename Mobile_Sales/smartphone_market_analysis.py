"""
Project-Based Learning (ML Lab): Smartphone Market & Mobile Sales Analysis
Prepared by: Aniruddha Jana | Student ID: BWU/BCA/24/432 | Brainware University
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F9FAFB",
    "axes.edgecolor": "#D1D5DB",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#1F2937",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "text.color": "#111827",
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 12.8,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": ":",
    "grid.alpha": 0.85,
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "mobile_sales.xlsx")
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
CSV_DIR = os.path.join(BASE_DIR, "outputs", "csv")
REPORT_XLSX = os.path.join(BASE_DIR, "outputs", "Mobile_Sales_Analysis_Report.xlsx")

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

ROYAL = "#1D4ED8"
BLUE = "#2563EB"
SKY = "#0284C7"
CHARCOAL = "#18181B"
AMBER = "#D97706"
ROSE = "#BE123C"
EMERALD = "#059669"


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, filename), dpi=180, bbox_inches="tight")
    plt.close()


def normalize_minmax(series):
    span = series.max() - series.min()
    return (series - series.min()) / span if span > 0 else 0.0


def parse_ram_gb(value):
    text = str(value).strip()
    if not text:
        return np.nan
    try:
        num = float(text.split()[0])
        # Legacy MB entries (e.g., 512, 768) -> convert to GB
        return round(num / 1024.0, 2) if num >= 100 else num
    except ValueError:
        return np.nan


def run_analysis():
    df = pd.read_excel(DATA_FILE, sheet_name="Sales")
    for c in ["Brands", "Models", "Mobile"]:
        df[c] = df[c].astype(str).str.strip()

    df["Memory_GB"] = df["Memory"].apply(parse_ram_gb)
    df["Memory_GB"] = df["Memory_GB"].fillna(df["Memory_GB"].median())
    df["Storage_GB"] = pd.to_numeric(df["Storage"], errors="coerce").fillna(64)
    df["Discount_Pct"] = np.where(
        df["Original Price"] > 0, df["Discount"] / df["Original Price"] * 100, 0.0
    ).round(2)

    # Binary label: Good Product = Rating >= 4.3 (median rating threshold)
    df["Good_Product"] = (df["Rating"] >= 4.3).astype(int)

    # Overview 1: Price & Rating Distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    sns.histplot(df["Selling Price"] / 1000.0, bins=30, kde=True, color=ROYAL, alpha=0.68, edgecolor="#FFFFFF", ax=ax1)
    ax1.axvline(df["Selling Price"].median() / 1000.0, color=CHARCOAL, linestyle="--", linewidth=1.4,
                label=f"Median: ₹{df['Selling Price'].median()/1000:.1f}K")
    ax1.set_title("Smartphone Selling Price Distribution")
    ax1.set_xlabel("Selling Price (₹ Thousands)")
    ax1.set_ylabel("Listing Count")
    ax1.legend(frameon=True)

    sns.histplot(df["Rating"], bins=22, kde=True, color=SKY, alpha=0.68, edgecolor="#FFFFFF", ax=ax2)
    ax2.axvline(df["Rating"].median(), color=CHARCOAL, linestyle="--", linewidth=1.4,
                label=f"Median: {df['Rating'].median():.1f} ★")
    ax2.set_title("Customer Rating Distribution")
    ax2.set_xlabel("Rating (out of 5.0)")
    ax2.set_ylabel("Listing Count")
    ax2.legend(frameon=True)
    save_chart("00_Overview_Distributions.png")

    # Overview 2: Correlation Matrix
    num_cols = ["Memory_GB", "Storage_GB", "Selling Price", "Original Price", "Discount", "Discount_Pct", "Rating", "Good_Product"]
    plt.figure(figsize=(8.0, 5.8))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="PuBu",
                linewidths=0.6, linecolor="#FFFFFF", square=True, cbar_kws={"shrink": 0.85})
    plt.title("Correlation Matrix — Mobile Market Features")
    save_chart("00_Correlation_Heatmap.png")

    # Q1: Brand Listing Counts
    q1 = df.groupby("Brands", as_index=False).agg(
        Total_Listings=("Mobile", "count"),
        Unique_Models=("Models", "nunique")
    ).sort_values("Total_Listings", ascending=False)
    q1["Market_Share_Pct"] = (q1["Total_Listings"] / len(df) * 100).round(2)
    q1.to_csv(os.path.join(CSV_DIR, "Q1_Brand_Models.csv"), index=False)

    plt.figure(figsize=(9.0, 5.3))
    bars = plt.barh(q1["Brands"][::-1], q1["Total_Listings"][::-1], color=sns.color_palette("Blues", len(q1)))
    plt.xlabel("Number of Smartphone Listings")
    plt.title("Q1: Smartphone Listings by Brand (17 Brands)")
    for idx, b in enumerate(bars):
        share = q1["Market_Share_Pct"].iloc[::-1].iloc[idx]
        plt.text(b.get_width() + 9, b.get_y() + b.get_height()/2, f"{int(b.get_width())} ({share:.1f}%)", va="center", fontsize=8.1, fontweight="bold")
    plt.xlim(0, q1["Total_Listings"].max() * 1.24)
    save_chart("Q1_Brand_Models.png")

    # Q2: Top 10 Most Expensive Models
    q2 = df.groupby(["Brands", "Mobile"], as_index=False).agg(
        Max_Selling_Price=("Selling Price", "max"),
        Original_Price=("Original Price", "max"),
        Rating=("Rating", "mean")
    ).sort_values("Max_Selling_Price", ascending=False).head(10)
    q2["Rating"] = q2["Rating"].round(2)
    q2.to_csv(os.path.join(CSV_DIR, "Q2_Top10_Expensive.csv"), index=False)

    plt.figure(figsize=(9.2, 4.9))
    bars = plt.barh(q2["Mobile"][::-1], q2["Max_Selling_Price"][::-1] / 1000.0, color=ROSE, alpha=0.88)
    plt.xlabel("Maximum Selling Price (₹ Thousands)")
    plt.title("Q2: Top 10 Most Expensive Smartphone Models")
    for b in bars:
        plt.text(b.get_width() + 2.5, b.get_y() + b.get_height()/2, f"₹{b.get_width():.1f}K", va="center", fontweight="bold")
    plt.xlim(0, (q2["Max_Selling_Price"].max() / 1000.0) * 1.18)
    save_chart("Q2_Top10_Expensive.png")

    # Q3: Average Selling Price per Brand
    q3 = df.groupby("Brands", as_index=False).agg(
        Avg_Selling_Price=("Selling Price", "mean"),
        Median_Price=("Selling Price", "median"),
        Count=("Mobile", "count")
    ).sort_values("Avg_Selling_Price", ascending=False)
    q3["Avg_Selling_Price"] = q3["Avg_Selling_Price"].round(2)
    q3.to_csv(os.path.join(CSV_DIR, "Q3_Avg_Price_Brand.csv"), index=False)

    plt.figure(figsize=(9.0, 5.3))
    bars = plt.barh(q3["Brands"][::-1], q3["Avg_Selling_Price"][::-1] / 1000.0, color=ROYAL, alpha=0.88)
    plt.xlabel("Average Selling Price (₹ Thousands)")
    plt.title("Q3: Mean Selling Price per Brand")
    for b in bars:
        plt.text(b.get_width() + 1.2, b.get_y() + b.get_height()/2, f"₹{b.get_width():.1f}K", va="center", fontsize=8.4, fontweight="bold")
    plt.xlim(0, (q3["Avg_Selling_Price"].max() / 1000.0) * 1.18)
    save_chart("Q3_Avg_Price_Brand.png")

    # Q4: Highest Average Discount per Brand
    q4 = df.groupby("Brands", as_index=False).agg(
        Avg_Discount_INR=("Discount", "mean"),
        Avg_Discount_Pct=("Discount_Pct", "mean"),
        Discounted_Models=("Discount", lambda s: (s > 0).sum())
    ).sort_values("Avg_Discount_INR", ascending=False)
    q4["Avg_Discount_INR"] = q4["Avg_Discount_INR"].round(2)
    q4["Avg_Discount_Pct"] = q4["Avg_Discount_Pct"].round(2)
    q4.to_csv(os.path.join(CSV_DIR, "Q4_Avg_Discount_Brand.csv"), index=False)

    plt.figure(figsize=(9.0, 5.3))
    bars = plt.barh(q4["Brands"][::-1], q4["Avg_Discount_INR"][::-1], color=AMBER, alpha=0.9)
    plt.xlabel("Average Discount Amount (₹)")
    plt.title("Q4: Average Discount Offered by Brand (₹)")
    for b in bars:
        plt.text(b.get_width() + 65, b.get_y() + b.get_height()/2, f"₹{round(b.get_width()):,}", va="center", fontsize=8.4, fontweight="bold")
    plt.xlim(0, q4["Avg_Discount_INR"].max() * 1.18)
    save_chart("Q4_Avg_Discount_Brand.png")

    # Q5: Rating vs Average Selling Price (manually tuned offsets to prevent overlap!)
    q5 = df.groupby("Brands", as_index=False).agg(
        Avg_Rating=("Rating", "mean"),
        Avg_Price=("Selling Price", "mean"),
        Listings=("Mobile", "count")
    ).sort_values("Avg_Rating", ascending=False)
    q5["Avg_Rating"] = q5["Avg_Rating"].round(3)
    q5["Avg_Price"] = q5["Avg_Price"].round(0)
    q5.to_csv(os.path.join(CSV_DIR, "Q5_Rating_vs_Price.csv"), index=False)

    label_offsets = {
        "Apple": (-38, -2),
        "Google Pixel": (8, -4),
        "IQOO": (7, -2),
        "POCO": (9, 8),
        "realme": (-42, -10),
        "vivo": (9, -2),
        "Xiaomi": (-40, 8),
        "OPPO": (10, -5),
        "Infinix": (8, -5),
        "SAMSUNG": (13, -3),
        "Motorola": (8, -2),
        "ASUS": (9, -2),
        "Nokia": (10, 6),
        "Lenovo": (9, -7),
        "LG": (8, -3),
        "HTC": (8, -3),
        "GIONEE": (9, -3),
    }

    plt.figure(figsize=(9.4, 5.1))
    plt.scatter(
        q5["Avg_Price"] / 1000.0, q5["Avg_Rating"],
        s=q5["Listings"] * 1.25 + 45, c=q5["Avg_Rating"], cmap="GnBu",
        alpha=0.9, edgecolors=CHARCOAL, linewidth=0.9
    )
    for _, row in q5.iterrows():
        dx, dy = label_offsets.get(row["Brands"], (6, 3))
        plt.annotate(
            row["Brands"], (row["Avg_Price"] / 1000.0, row["Avg_Rating"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold", color=CHARCOAL
        )
    plt.xlabel("Average Selling Price (₹ Thousands)")
    plt.ylabel("Average Customer Rating (out of 5.0)")
    plt.title("Q5: Brand Rating vs Mean Price (Bubble Size = Catalog Volume)")
    plt.xlim(2, 90)
    plt.ylim(3.78, 4.60)
    save_chart("Q5_Rating_vs_Price.png")

    # Q6: Storage Capacity vs Average Price
    std_caps = [8, 16, 32, 64, 128, 256, 512]
    q6 = df[df["Storage_GB"].isin(std_caps)].groupby("Storage_GB", as_index=False).agg(
        Avg_Price=("Selling Price", "mean"),
        Median_Price=("Selling Price", "median"),
        Model_Count=("Mobile", "count")
    ).sort_values("Storage_GB")
    q6["Avg_Price"] = q6["Avg_Price"].round(0)
    q6.to_csv(os.path.join(CSV_DIR, "Q6_Storage_vs_Price.csv"), index=False)

    plt.figure(figsize=(8.8, 4.8))
    x_labels = [f"{int(s)} GB" for s in q6["Storage_GB"]]
    bars = plt.bar(x_labels, q6["Avg_Price"] / 1000.0, color=sns.color_palette("Blues", len(q6)), width=0.58)
    plt.xlabel("Internal Storage Capacity")
    plt.ylabel("Average Selling Price (₹ Thousands)")
    plt.title("Q6: Average Smartphone Price by Internal Storage Tier")
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"₹{b.get_height():.1f}K", ha="center", fontweight="bold")
    plt.ylim(0, (q6["Avg_Price"].max() / 1000.0) * 1.18)
    save_chart("Q6_Storage_vs_Price.png")

    # Q7: Max Discount Amount & Percentage
    q7_amt = df.sort_values("Discount", ascending=False).drop_duplicates(subset=["Mobile"]).head(10)[
        ["Brands", "Mobile", "Original Price", "Selling Price", "Discount", "Discount_Pct"]
    ]
    q7_pct = df.sort_values("Discount_Pct", ascending=False).drop_duplicates(subset=["Mobile"]).head(10)[
        ["Brands", "Mobile", "Original Price", "Selling Price", "Discount", "Discount_Pct"]
    ]
    q7_amt.to_csv(os.path.join(CSV_DIR, "Q7_Top_Discount_Amount.csv"), index=False)
    q7_pct.to_csv(os.path.join(CSV_DIR, "Q7_Top_Discount_Pct.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    b1 = ax1.barh(q7_amt["Mobile"].head(8)[::-1], q7_amt["Discount"].head(8)[::-1] / 1000.0, color=ROSE)
    ax1.set_title("Top 8 Discounts by Amount (₹)")
    ax1.set_xlabel("Discount (₹ Thousands)")
    for b in b1:
        ax1.text(b.get_width() + 1.2, b.get_y() + b.get_height()/2, f"₹{b.get_width():.1f}K", va="center", fontsize=8.4, fontweight="bold")
    ax1.set_xlim(0, (q7_amt["Discount"].max() / 1000.0) * 1.24)

    b2 = ax2.barh(q7_pct["Mobile"].head(8)[::-1], q7_pct["Discount_Pct"].head(8)[::-1], color=SKY)
    ax2.set_title("Top 8 Discounts by Percentage (%)")
    ax2.set_xlabel("Discount (% of Original Price)")
    for b in b2:
        ax2.text(b.get_width() + 1.2, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontsize=8.4, fontweight="bold")
    ax2.set_xlim(0, q7_pct["Discount_Pct"].max() * 1.22)
    save_chart("Q7_Discounts_Amount_Pct.png")

    # Q8: Best Memory / Storage Balance
    q8_sub = df[(df["Memory_GB"].isin([2, 3, 4, 6, 8, 12])) & (df["Storage_GB"].isin([32, 64, 128, 256, 512]))].copy()
    q8_sub["Combo"] = q8_sub["Memory_GB"].astype(int).astype(str) + "GB / " + q8_sub["Storage_GB"].astype(int).astype(str) + "GB"
    q8 = q8_sub.groupby("Combo", as_index=False).agg(
        Count=("Mobile", "count"),
        Avg_Price=("Selling Price", "mean"),
        Avg_Rating=("Rating", "mean")
    )
    q8 = q8[q8["Count"] >= 15].copy()
    q8["Balance_Score"] = (0.55 * normalize_minmax(q8["Avg_Rating"]) + 0.45 * (1 - normalize_minmax(q8["Avg_Price"]))) * 100
    q8["Avg_Price"] = q8["Avg_Price"].round(0)
    q8["Avg_Rating"] = q8["Avg_Rating"].round(3)
    q8["Balance_Score"] = q8["Balance_Score"].round(2)
    q8 = q8.sort_values("Balance_Score", ascending=False)
    q8.to_csv(os.path.join(CSV_DIR, "Q8_Memory_Storage_Balance.csv"), index=False)

    plt.figure(figsize=(9.0, 5.0))
    bars = plt.barh(q8["Combo"][::-1], q8["Balance_Score"][::-1], color=sns.color_palette("GnBu", len(q8)))
    plt.xlabel("Price-Rating Balance Score (0–100)")
    plt.title("Q8: RAM / Storage Combinations Ranked by Balance Score")
    for b in bars:
        plt.text(b.get_width() + 1.0, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontsize=8.4, fontweight="bold")
    plt.xlim(0, 105)
    save_chart("Q8_Memory_Storage_Balance.png")

    # Q9: Top 10 Value-for-Money Smartphones
    vdf = df.drop_duplicates(subset=["Mobile", "Memory_GB", "Storage_GB"]).copy()
    vdf["Value_Score"] = (
        0.30 * normalize_minmax(vdf["Rating"]) +
        0.25 * (1 - normalize_minmax(vdf["Selling Price"])) +
        0.20 * normalize_minmax(vdf["Discount_Pct"]) +
        0.15 * normalize_minmax(np.log1p(vdf["Storage_GB"])) +
        0.10 * normalize_minmax(np.log1p(vdf["Memory_GB"]))
    ) * 100
    vdf["Value_Score"] = vdf["Value_Score"].round(2)
    q9 = vdf.sort_values("Value_Score", ascending=False).head(10)[
        ["Brands", "Mobile", "Memory_GB", "Storage_GB", "Selling Price", "Discount_Pct", "Rating", "Value_Score"]
    ]
    q9.to_csv(os.path.join(CSV_DIR, "Q9_Top10_Value_For_Money.csv"), index=False)

    plt.figure(figsize=(9.0, 4.9))
    bars = plt.barh(q9["Mobile"][::-1], q9["Value_Score"][::-1], color=SKY)
    plt.xlabel("Composite Value-for-Money Score (0–100)")
    plt.title("Q9: Top 10 Value-for-Money Smartphones")
    for b in bars:
        plt.text(b.get_width() + 0.7, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontweight="bold")
    plt.xlim(0, 100)
    save_chart("Q9_Value_For_Money.png")

    # Q10: Random Forest Classifier for 'Good Product' (Rating >= 4.3)
    features = ["Selling Price", "Original Price", "Discount", "Discount_Pct", "Memory_GB", "Storage_GB"]
    X = df[features]
    y = df["Good_Product"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=7, stratify=y)
    clf = RandomForestClassifier(n_estimators=250, max_depth=11, random_state=7)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    imp = pd.DataFrame({
        "Feature": features,
        "Importance_Pct": (clf.feature_importances_ * 100).round(2),
        "Corr_with_GoodProduct": [round(float(df[f].corr(y)), 3) for f in features]
    }).sort_values("Importance_Pct", ascending=False)
    imp.to_csv(os.path.join(CSV_DIR, "Q10_Good_Product_Factors.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))
    b1 = ax1.barh(imp["Feature"][::-1], imp["Importance_Pct"][::-1], color=ROYAL)
    ax1.set_title(f"Feature Importance (Accuracy: {acc*100:.1f}%, F1: {f1*100:.1f}%)")
    ax1.set_xlabel("Relative Importance (%)")
    for b in b1:
        ax1.text(b.get_width() + 0.5, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontweight="bold")
    ax1.set_xlim(0, imp["Importance_Pct"].max() * 1.24)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Standard (<4.3)", "Good (>=4.3)"],
                yticklabels=["Standard (<4.3)", "Good (>=4.3)"], ax=ax2)
    ax2.set_title("Confusion Matrix (20% Hold-Out Test Set)")
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    save_chart("Q10_Good_Product_Analysis.png")

    # Export multi-sheet Excel report
    with pd.ExcelWriter(REPORT_XLSX, engine="openpyxl") as writer:
        q1.to_excel(writer, sheet_name="Q1_Brand_Models", index=False)
        q2.to_excel(writer, sheet_name="Q2_Top_Expensive", index=False)
        q3.to_excel(writer, sheet_name="Q3_Avg_Price", index=False)
        q4.to_excel(writer, sheet_name="Q4_Avg_Discount", index=False)
        q5.to_excel(writer, sheet_name="Q5_Rating_Price", index=False)
        q6.to_excel(writer, sheet_name="Q6_Storage_Price", index=False)
        q7_amt.to_excel(writer, sheet_name="Q7_Discount_Amt", index=False)
        q7_pct.to_excel(writer, sheet_name="Q7_Discount_Pct", index=False)
        q8.to_excel(writer, sheet_name="Q8_Mem_Storage", index=False)
        q9.to_excel(writer, sheet_name="Q9_Value_Score", index=False)
        imp.to_excel(writer, sheet_name="Q10_Good_Product", index=False)

    summary = {
        "total_rows": int(len(df)),
        "brands": int(df["Brands"].nunique()),
        "avg_price": int(round(float(df["Selling Price"].mean()))),
        "median_price": int(round(float(df["Selling Price"].median()))),
        "avg_rating": round(float(df["Rating"].mean()), 3),
        "good_product_count": int(df["Good_Product"].sum()),
        "good_product_pct": round(float(df["Good_Product"].mean() * 100), 1),
        "q1_top": q1.iloc[0].to_dict(),
        "q2_top": q2.iloc[0].to_dict(),
        "q3_top": q3.iloc[0].to_dict(),
        "q3_bottom": q3.iloc[-1].to_dict(),
        "q4_top": q4.iloc[0].to_dict(),
        "q5_top": q5.iloc[0].to_dict(),
        "q5_top3": q5.head(3).to_dict("records"),
        "q6_low": q6.iloc[0].to_dict(),
        "q6_high": q6.iloc[-1].to_dict(),
        "q7_amt_top": q7_amt.iloc[0].to_dict(),
        "q7_pct_top": q7_pct.iloc[0].to_dict(),
        "q8_top": q8.iloc[0].to_dict(),
        "q9_top": q9.iloc[0].to_dict(),
        "q10_acc": round(float(acc * 100), 2),
        "q10_prec": round(float(prec * 100), 2),
        "q10_rec": round(float(rec * 100), 2),
        "q10_f1": round(float(f1 * 100), 2),
        "q10_top_features": imp.head(3).to_dict("records"),
    }
    with open(os.path.join(BASE_DIR, "outputs", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Mobile analysis done | RF Acc={summary['q10_acc']}% Prec={summary['q10_prec']}% Rec={summary['q10_rec']}% F1={summary['q10_f1']}%")
    print("Good product %:", summary["good_product_pct"], "| Apple avg:", summary["q3_top"]["Avg_Selling_Price"], "| Motorola disc:", summary["q4_top"]["Avg_Discount_INR"])


if __name__ == "__main__":
    run_analysis()
