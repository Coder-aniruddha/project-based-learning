"""
Project-Based Learning (ML Lab): Fast Food Nutritional Audit & Analysis
Prepared by: Aniruddha Jana | Student ID: BWU/BCA/24/432 | Brainware University
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
DATA_FILE = os.path.join(BASE_DIR, "fastfood.csv")
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
CSV_DIR = os.path.join(BASE_DIR, "outputs", "csv")
REPORT_XLSX = os.path.join(BASE_DIR, "outputs", "FastFood_Analysis_Report.xlsx")

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

ORANGE = "#EA580C"
RUST = "#C2410C"
AMBER = "#D97706"
CRIMSON = "#BE123C"
EMERALD = "#059669"
SLATE_BLUE = "#334155"
CHARCOAL = "#18181B"


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, filename), dpi=180, bbox_inches="tight")
    plt.close()


def normalize_minmax(series):
    span = series.max() - series.min()
    return (series - series.min()) / span if span > 0 else 0.0


def shorten_label(text, max_len=34):
    text = str(text).strip()
    return text if len(text) <= max_len else text[:max_len - 1].rstrip() + "…"


def run_analysis():
    df = pd.read_csv(DATA_FILE)
    df["restaurant"] = df["restaurant"].astype(str).str.strip()
    df["item"] = df["item"].astype(str).str.strip()

    # Raw 'salad' column has 'Other' for all 515 rows; extract true salad items via text matching
    df["Food_Type"] = np.where(df["item"].str.contains("salad", case=False, na=False), "Salad", "Other")

    # Median imputation on micronutrients for composite index calculations
    df_imp = df.copy()
    for col in ["fiber", "protein", "vit_a", "vit_c", "calcium"]:
        df_imp[col] = df_imp[col].fillna(df_imp[col].median())

    # Overview 1: Calorie histogram & chain boxplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.5))
    sns.histplot(df["calories"], bins=26, kde=True, color=ORANGE, alpha=0.68, edgecolor="#FFFFFF", ax=ax1)
    ax1.axvline(df["calories"].median(), color=CHARCOAL, linestyle="--", linewidth=1.4,
                label=f"Median: {df['calories'].median():.0f} kcal")
    ax1.set_title("Calorie Distribution Across All Menu Items")
    ax1.set_xlabel("Calories (kcal)")
    ax1.set_ylabel("Item Count")
    ax1.legend(frameon=True)

    sns.boxplot(data=df, x="restaurant", y="calories", palette="Set3", ax=ax2)
    ax2.set_title("Calorie Spread by Restaurant Chain")
    ax2.set_xlabel("")
    ax2.set_ylabel("Calories (kcal)")
    ax2.tick_params(axis="x", rotation=28)
    save_chart("00_Overview_Distributions.png")

    # Overview 2: Nutritional Correlation Heatmap
    nut_cols = ["calories", "total_fat", "sat_fat", "trans_fat", "cholesterol", "sodium", "total_carb", "fiber", "sugar", "protein"]
    plt.figure(figsize=(8.2, 6.0))
    sns.heatmap(df_imp[nut_cols].corr(), annot=True, fmt=".2f", cmap="OrRd",
                linewidths=0.6, linecolor="#FFFFFF", square=True, cbar_kws={"shrink": 0.85})
    plt.title("Correlation Matrix — Fast Food Nutritional Attributes")
    save_chart("00_Correlation_Heatmap.png")

    # Q1: Restaurant Menu Sizes
    q1 = df.groupby("restaurant", as_index=False).agg(Item_Count=("item", "count")).sort_values("Item_Count", ascending=False)
    q1["Share_Pct"] = (q1["Item_Count"] / len(df) * 100).round(2)
    q1.to_csv(os.path.join(CSV_DIR, "Q1_Restaurant_Item_Count.csv"), index=False)

    plt.figure(figsize=(8.8, 4.7))
    bars = plt.barh(q1["restaurant"][::-1], q1["Item_Count"][::-1], color=sns.color_palette("Oranges", len(q1)))
    plt.xlabel("Number of Menu Items")
    plt.title("Q1: Total Menu Items by Restaurant Chain")
    for idx, b in enumerate(bars):
        pct = q1["Share_Pct"].iloc[::-1].iloc[idx]
        plt.text(b.get_width() + 1.8, b.get_y() + b.get_height()/2, f"{int(b.get_width())} ({pct:.1f}%)", va="center", fontsize=8.8, fontweight="bold")
    plt.xlim(0, q1["Item_Count"].max() * 1.24)
    save_chart("Q1_Restaurant_Items.png")

    # Q2: Top 10 Highest-Calorie Items
    q2 = df.sort_values("calories", ascending=False).head(10)[["restaurant", "item", "calories", "total_fat", "sodium", "protein"]]
    q2.to_csv(os.path.join(CSV_DIR, "Q2_Top10_Calories.csv"), index=False)

    q2_p = q2.copy()
    q2_p["Label"] = q2_p["item"].apply(lambda s: shorten_label(s, 33)) + " (" + q2_p["restaurant"] + ")"
    plt.figure(figsize=(9.8, 4.9))
    bars = plt.barh(q2_p["Label"][::-1], q2_p["calories"][::-1], color=CRIMSON, alpha=0.88)
    plt.xlabel("Calories (kcal)")
    plt.title("Q2: Top 10 Highest-Calorie Fast Food Items")
    for b in bars:
        plt.text(b.get_width() + 28, b.get_y() + b.get_height()/2, f"{int(b.get_width()):,} kcal", va="center", fontsize=8.6, fontweight="bold")
    plt.xlim(0, q2["calories"].max() * 1.22)
    save_chart("Q2_Top10_Calories.png")

    # Q3: Mean Calories per Restaurant
    q3 = df.groupby("restaurant", as_index=False).agg(
        Avg_Calories=("calories", "mean"),
        Median_Calories=("calories", "median"),
        Max_Calories=("calories", "max")
    ).sort_values("Avg_Calories", ascending=False)
    q3["Avg_Calories"] = q3["Avg_Calories"].round(1)
    q3.to_csv(os.path.join(CSV_DIR, "Q3_Avg_Calories.csv"), index=False)

    plt.figure(figsize=(8.8, 4.7))
    bars = plt.barh(q3["restaurant"][::-1], q3["Avg_Calories"][::-1], color=ORANGE, alpha=0.9)
    plt.xlabel("Average Calories (kcal)")
    plt.title("Q3: Mean Calorie Content per Restaurant")
    for b in bars:
        plt.text(b.get_width() + 8, b.get_y() + b.get_height()/2, f"{b.get_width():.1f} kcal", va="center", fontsize=8.7, fontweight="bold")
    plt.xlim(0, q3["Avg_Calories"].max() * 1.22)
    save_chart("Q3_Avg_Calories.png")

    # Q4: Mean Protein per Restaurant
    q4 = df.groupby("restaurant", as_index=False).agg(
        Avg_Protein_g=("protein", "mean"),
        Max_Protein_g=("protein", "max")
    ).sort_values("Avg_Protein_g", ascending=False)
    q4["Avg_Protein_g"] = q4["Avg_Protein_g"].round(2)
    q4.to_csv(os.path.join(CSV_DIR, "Q4_Avg_Protein.csv"), index=False)

    plt.figure(figsize=(8.8, 4.7))
    bars = plt.barh(q4["restaurant"][::-1], q4["Avg_Protein_g"][::-1], color=EMERALD, alpha=0.88)
    plt.xlabel("Average Protein (grams)")
    plt.title("Q4: Average Protein Content per Restaurant")
    for b in bars:
        plt.text(b.get_width() + 0.6, b.get_y() + b.get_height()/2, f"{b.get_width():.1f} g", va="center", fontsize=8.8, fontweight="bold")
    plt.xlim(0, q4["Avg_Protein_g"].max() * 1.18)
    save_chart("Q4_Avg_Protein.png")

    # Q5: Highest & Lowest Mean Total Fat
    q5 = df.groupby("restaurant", as_index=False).agg(
        Avg_Total_Fat_g=("total_fat", "mean"),
        Avg_Sat_Fat_g=("sat_fat", "mean")
    ).sort_values("Avg_Total_Fat_g", ascending=False)
    q5["Avg_Total_Fat_g"] = q5["Avg_Total_Fat_g"].round(2)
    q5["Avg_Sat_Fat_g"] = q5["Avg_Sat_Fat_g"].round(2)
    q5.to_csv(os.path.join(CSV_DIR, "Q5_Avg_Total_Fat.csv"), index=False)

    bar_cols = [CRIMSON if i == 0 else (EMERALD if i == len(q5) - 1 else SLATE_BLUE) for i in range(len(q5))]
    plt.figure(figsize=(8.8, 4.7))
    bars = plt.barh(q5["restaurant"][::-1], q5["Avg_Total_Fat_g"][::-1], color=bar_cols[::-1], alpha=0.9)
    plt.xlabel("Average Total Fat (grams)")
    plt.title("Q5: Mean Total Fat by Chain (Red = Highest, Green = Lowest)")
    for b in bars:
        plt.text(b.get_width() + 0.5, b.get_y() + b.get_height()/2, f"{b.get_width():.2f} g", va="center", fontsize=8.7, fontweight="bold")
    plt.xlim(0, q5["Avg_Total_Fat_g"].max() * 1.2)
    save_chart("Q5_Avg_Total_Fat.png")

    # Q6: Highest Sugar Items & Calories
    q6 = df.sort_values("sugar", ascending=False).head(10)[["restaurant", "item", "sugar", "calories", "total_carb"]]
    q6.to_csv(os.path.join(CSV_DIR, "Q6_Highest_Sugar.csv"), index=False)

    q6_p = q6.head(8).copy()
    q6_p["Label"] = q6_p["item"].apply(lambda s: shorten_label(s, 31)) + " (" + q6_p["restaurant"] + ")"
    plt.figure(figsize=(9.8, 4.8))
    y_pos = np.arange(len(q6_p))
    bars = plt.barh(y_pos, q6_p["sugar"][::-1], color=RUST, alpha=0.88)
    plt.yticks(y_pos, q6_p["Label"][::-1])
    plt.xlabel("Sugar Content (grams)")
    plt.title("Q6: Top 8 Highest-Sugar Items (with Calorie Totals)")
    cals_rev = q6_p["calories"][::-1].values
    for idx, b in enumerate(bars):
        plt.text(b.get_width() + 1.1, b.get_y() + b.get_height()/2,
                 f"{int(b.get_width())} g ({int(cals_rev[idx]):,} kcal)", va="center", fontsize=8.4, fontweight="bold")
    plt.xlim(0, q6_p["sugar"].max() * 1.38)
    save_chart("Q6_Highest_Sugar.png")

    # Q7: Salad vs Other Food Items
    q7 = df.groupby("Food_Type", as_index=False).agg(
        Item_Count=("item", "count"),
        Avg_Calories=("calories", "mean"),
        Avg_Total_Fat=("total_fat", "mean"),
        Avg_Total_Carb=("total_carb", "mean"),
        Avg_Protein=("protein", "mean")
    )
    for c in ["Avg_Calories", "Avg_Total_Fat", "Avg_Total_Carb", "Avg_Protein"]:
        q7[c] = q7[c].round(2)
    q7.to_csv(os.path.join(CSV_DIR, "Q7_Salad_vs_Other.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    b1 = ax1.bar(q7["Food_Type"], q7["Avg_Calories"], color=[SLATE_BLUE, EMERALD], width=0.48)
    ax1.set_title("Mean Calories: Salad vs Other")
    ax1.set_ylabel("Calories (kcal)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 10, f"{b.get_height():.1f}", ha="center", fontweight="bold")
    ax1.set_ylim(0, q7["Avg_Calories"].max() * 1.18)

    metrics = ["Avg_Total_Fat", "Avg_Total_Carb", "Avg_Protein"]
    x = np.arange(len(metrics))
    w = 0.34
    other_v = q7[q7["Food_Type"] == "Other"][metrics].values[0]
    salad_v = q7[q7["Food_Type"] == "Salad"][metrics].values[0]
    r1 = ax2.bar(x - w/2, other_v, w, label="Other Items", color=SLATE_BLUE)
    r2 = ax2.bar(x + w/2, salad_v, w, label="Salad Items", color=EMERALD)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Total Fat (g)", "Carbs (g)", "Protein (g)"])
    ax2.set_title("Macronutrient Comparison (grams)")
    ax2.legend(frameon=True)
    for grp in (r1, r2):
        for b in grp:
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.9, f"{b.get_height():.1f}", ha="center", fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, max(other_v.max(), salad_v.max()) * 1.2)
    save_chart("Q7_Salad_vs_Other.png")

    # Q8: Best Low-Calorie & High-Protein Combination
    q8 = df_imp.groupby("restaurant", as_index=False).agg(
        Avg_Calories=("calories", "mean"),
        Avg_Protein=("protein", "mean")
    )
    q8["Protein_per_100kcal"] = (q8["Avg_Protein"] / q8["Avg_Calories"] * 100).round(2)
    q8["Efficiency_Score"] = (0.50 * normalize_minmax(q8["Avg_Protein"]) + 0.50 * (1 - normalize_minmax(q8["Avg_Calories"]))) * 100
    q8["Efficiency_Score"] = q8["Efficiency_Score"].round(2)
    q8["Avg_Calories"] = q8["Avg_Calories"].round(1)
    q8["Avg_Protein"] = q8["Avg_Protein"].round(1)
    q8 = q8.sort_values("Protein_per_100kcal", ascending=False)
    q8.to_csv(os.path.join(CSV_DIR, "Q8_LowCal_HighProtein.csv"), index=False)

    plt.figure(figsize=(8.8, 4.8))
    bars = plt.barh(q8["restaurant"][::-1], q8["Protein_per_100kcal"][::-1], color=EMERALD, alpha=0.88)
    plt.xlabel("Protein Density (grams of Protein per 100 kcal)")
    plt.title("Q8: Best Low-Calorie, High-Protein Restaurant Chains")
    for b in bars:
        plt.text(b.get_width() + 0.12, b.get_y() + b.get_height()/2, f"{b.get_width():.2f} g / 100 kcal", va="center", fontsize=8.6, fontweight="bold")
    plt.xlim(0, q8["Protein_per_100kcal"].max() * 1.28)
    save_chart("Q8_LowCal_HighProtein.png")

    # Q9: Top 10 Least Healthy Items (Health Risk Score)
    hr = df_imp.copy()
    hr["Health_Risk_Score"] = (
        0.25 * normalize_minmax(hr["calories"]) +
        0.20 * normalize_minmax(hr["total_fat"]) +
        0.20 * normalize_minmax(hr["sat_fat"]) +
        0.10 * normalize_minmax(hr["trans_fat"]) +
        0.10 * normalize_minmax(hr["cholesterol"]) +
        0.15 * normalize_minmax(hr["sodium"])
    ) * 100
    hr["Health_Risk_Score"] = hr["Health_Risk_Score"].round(2)
    q9 = hr.sort_values("Health_Risk_Score", ascending=False).head(10)[
        ["restaurant", "item", "calories", "total_fat", "sat_fat", "trans_fat", "cholesterol", "sodium", "Health_Risk_Score"]
    ]
    q9.to_csv(os.path.join(CSV_DIR, "Q9_Top10_Least_Healthy.csv"), index=False)

    q9_p = q9.copy()
    q9_p["Label"] = q9_p["item"].apply(lambda s: shorten_label(s, 31)) + " (" + q9_p["restaurant"] + ")"
    plt.figure(figsize=(9.8, 4.9))
    bars = plt.barh(q9_p["Label"][::-1], q9_p["Health_Risk_Score"][::-1], color=sns.color_palette("YlOrRd", 10))
    plt.xlabel("Health Risk Score (0–100, Higher = Less Healthy)")
    plt.title("Q9: Top 10 Highest Health-Risk Menu Items")
    for b in bars:
        plt.text(b.get_width() + 1.0, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontweight="bold")
    plt.xlim(0, 102)
    save_chart("Q9_Health_Risk_Score.png")

    # Q10: Overall Healthiest Restaurant Menu Ranking
    rest = df_imp.groupby("restaurant", as_index=False).agg(
        Avg_Calories=("calories", "mean"),
        Avg_Fat=("total_fat", "mean"),
        Avg_Sugar=("sugar", "mean"),
        Avg_Sodium=("sodium", "mean"),
        Avg_Fiber=("fiber", "mean"),
        Avg_Protein=("protein", "mean"),
        Avg_VitA=("vit_a", "mean"),
        Avg_VitC=("vit_c", "mean"),
        Avg_Calcium=("calcium", "mean"),
    )
    rest["Micronutrient_Index"] = (
        normalize_minmax(rest["Avg_VitA"]) +
        normalize_minmax(rest["Avg_VitC"]) +
        normalize_minmax(rest["Avg_Calcium"])
    ) / 3.0
    rest["Healthiness_Score"] = (
        0.15 * (1 - normalize_minmax(rest["Avg_Calories"])) +
        0.15 * (1 - normalize_minmax(rest["Avg_Fat"])) +
        0.10 * (1 - normalize_minmax(rest["Avg_Sugar"])) +
        0.15 * (1 - normalize_minmax(rest["Avg_Sodium"])) +
        0.15 * normalize_minmax(rest["Avg_Fiber"]) +
        0.15 * normalize_minmax(rest["Avg_Protein"]) +
        0.15 * rest["Micronutrient_Index"]
    ) * 100
    rest["Healthiness_Score"] = rest["Healthiness_Score"].round(2)
    q10 = rest.sort_values("Healthiness_Score", ascending=False).round(1)
    q10.to_csv(os.path.join(CSV_DIR, "Q10_Healthiest_Restaurant.csv"), index=False)

    plt.figure(figsize=(8.8, 4.8))
    bars = plt.barh(q10["restaurant"][::-1], q10["Healthiness_Score"][::-1], color=sns.color_palette("YlGn", len(q10)))
    plt.xlabel("Overall Menu Healthiness Index (0–100)")
    plt.title("Q10: Healthiest Overall Fast Food Restaurant Ranking")
    for b in bars:
        plt.text(b.get_width() + 0.9, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontweight="bold")
    plt.xlim(0, 95)
    save_chart("Q10_Healthiest_Restaurant.png")

    # Export multi-sheet Excel report
    with pd.ExcelWriter(REPORT_XLSX, engine="openpyxl") as writer:
        q1.to_excel(writer, sheet_name="Q1_Item_Count", index=False)
        q2.to_excel(writer, sheet_name="Q2_Top_Calories", index=False)
        q3.to_excel(writer, sheet_name="Q3_Avg_Calories", index=False)
        q4.to_excel(writer, sheet_name="Q4_Avg_Protein", index=False)
        q5.to_excel(writer, sheet_name="Q5_Avg_Total_Fat", index=False)
        q6.to_excel(writer, sheet_name="Q6_Highest_Sugar", index=False)
        q7.to_excel(writer, sheet_name="Q7_Salad_vs_Other", index=False)
        q8.to_excel(writer, sheet_name="Q8_LowCal_HighProtein", index=False)
        q9.to_excel(writer, sheet_name="Q9_Health_Risk", index=False)
        q10.to_excel(writer, sheet_name="Q10_Healthiest_Rest", index=False)

    summary = {
        "total_items": int(len(df)),
        "restaurants": int(df["restaurant"].nunique()),
        "avg_calories": round(float(df["calories"].mean()), 1),
        "avg_sodium": int(round(float(df["sodium"].mean()))),
        "salad_count": int((df["Food_Type"] == "Salad").sum()),
        "q1_top": q1.iloc[0].to_dict(),
        "q2_top": q2.iloc[0].to_dict(),
        "q3_top": q3.iloc[0].to_dict(),
        "q3_low": q3.iloc[-1].to_dict(),
        "q4_top": q4.iloc[0].to_dict(),
        "q5_high": q5.iloc[0].to_dict(),
        "q5_low": q5.iloc[-1].to_dict(),
        "q6_top": q6.iloc[0].to_dict(),
        "q7": q7.to_dict("records"),
        "q8_top": q8.iloc[0].to_dict(),
        "q9_top": q9.iloc[0].to_dict(),
        "q10_top": q10.iloc[0][["restaurant", "Healthiness_Score", "Avg_Calories", "Avg_Fat", "Avg_Fiber"]].to_dict(),
        "q10_bottom": q10.iloc[-1][["restaurant", "Healthiness_Score", "Avg_Calories", "Avg_Fat", "Avg_Fiber"]].to_dict(),
    }
    with open(os.path.join(BASE_DIR, "outputs", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Fast Food analysis done | Avg sodium:", summary["avg_sodium"], "mg | Top chain:", summary["q10_top"]["restaurant"])


if __name__ == "__main__":
    run_analysis()
