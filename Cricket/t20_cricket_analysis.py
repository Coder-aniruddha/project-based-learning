"""
Project-Based Learning (ML Lab): T20 World Cup 2026 Statistical Analysis
Prepared by: Aniruddha Jana | Student ID: BWU/BCA/24/432 | Brainware University
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Clean editorial plot theme (Emerald & Charcoal palette)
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
WORKBOOK = os.path.join(BASE_DIR, "MatchResults_refined_cleaned_2026_T20_World_Cup.xlsx")
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
CSV_DIR = os.path.join(BASE_DIR, "outputs", "csv")
REPORT_XLSX = os.path.join(BASE_DIR, "outputs", "Cricket_Analysis_Report.xlsx")

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

EMERALD = "#059669"
FOREST = "#065F46"
TEAL_DARK = "#0F766E"
SLATE = "#6B7280"
GOLD = "#D97706"
CRIMSON = "#BE123C"
CHARCOAL = "#18181B"


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, filename), dpi=180, bbox_inches="tight")
    plt.close()


def normalize_minmax(series):
    span = series.max() - series.min()
    return (series - series.min()) / span if span > 0 else 0.0


def load_data():
    bat = pd.read_excel(WORKBOOK, sheet_name="Batting")
    tbat = pd.read_excel(WORKBOOK, sheet_name="TeamBat")
    bowl = pd.read_excel(WORKBOOK, sheet_name="Bowling")

    # Standardize batting records
    bat["SR"] = pd.to_numeric(bat["SR"], errors="coerce").fillna(0.0)
    for c in ["Player", "Team", "Vs"]:
        bat[c] = bat[c].astype(str).str.strip()
    bat["Boundary_Runs"] = bat["4s"] * 4 + bat["6s"] * 6
    bat["Match_Key"] = bat.apply(
        lambda r: f"{r['Date']} | " + " vs ".join(sorted([r["Team"], r["Vs"]])), axis=1
    )

    # Remove empty separator rows in TeamBat
    tbat_clean = tbat.dropna(subset=["Team", "Vs", "Total", "Win", "Chase"]).copy()
    tbat_clean["Team"] = tbat_clean["Team"].astype(str).str.strip()
    tbat_clean["Vs"] = tbat_clean["Vs"].astype(str).str.strip()

    # Remove trailing empty rows in Bowling & coerce numerics
    bowl = bowl.dropna(subset=["Bowler"]).copy()
    bowl["Bowler"] = bowl["Bowler"].astype(str).str.strip()
    bowl["Team"] = bowl["Team"].astype(str).str.strip()
    for col in ["O", "M", "R", "W", "Econ", "Dots", "4s", "6s", "Wide", "NB", "Win"]:
        bowl[col] = pd.to_numeric(bowl[col], errors="coerce").fillna(0.0)

    return bat, tbat_clean, bowl


def run_analysis():
    bat, tbat, bowl = load_data()

    # Overview 1: Batting score & bowling economy distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    sns.histplot(bat["R"], bins=26, kde=True, color=EMERALD, alpha=0.65, edgecolor="#FFFFFF", ax=ax1)
    ax1.axvline(bat["R"].median(), color=CHARCOAL, linestyle="--", linewidth=1.4, label=f"Median: {bat['R'].median():.0f}")
    ax1.set_title("Individual Batting Score Distribution")
    ax1.set_xlabel("Runs per Innings")
    ax1.set_ylabel("Innings Count")
    ax1.legend(frameon=True)

    sns.histplot(bowl["Econ"], bins=22, kde=True, color=TEAL_DARK, alpha=0.65, edgecolor="#FFFFFF", ax=ax2)
    ax2.axvline(bowl["Econ"].median(), color=CHARCOAL, linestyle="--", linewidth=1.4, label=f"Median: {bowl['Econ'].median():.2f}")
    ax2.set_title("Bowler Economy Rate Distribution")
    ax2.set_xlabel("Economy Rate (Runs / Over)")
    ax2.set_ylabel("Spell Count")
    ax2.legend(frameon=True)
    save_chart("00_Overview_Distributions.png")

    # Overview 2: Correlation heatmap
    corr_cols = ["R", "B", "M", "4s", "6s", "SR", "Chase", "Win"]
    plt.figure(figsize=(7.6, 5.6))
    sns.heatmap(bat[corr_cols].corr(), annot=True, fmt=".2f", cmap="GnBu",
                linewidths=0.6, linecolor="#FFFFFF", square=True, cbar_kws={"shrink": 0.85})
    plt.title("Correlation Matrix — T20 Batting Indicators")
    save_chart("00_Correlation_Heatmap.png")

    # Player-level aggregates used across questions
    player_stats = bat.groupby(["Player", "Team"], as_index=False).agg(
        Total_Runs=("R", "sum"),
        Innings=("R", "count"),
        Total_Balls=("B", "sum"),
        Fours=("4s", "sum"),
        Sixes=("6s", "sum"),
    )
    player_stats["Strike_Rate"] = np.where(
        player_stats["Total_Balls"] > 0,
        player_stats["Total_Runs"] / player_stats["Total_Balls"] * 100,
        0.0
    ).round(2)
    player_stats["Boundary_Runs"] = player_stats["Fours"] * 4 + player_stats["Sixes"] * 6
    player_stats["Boundary_Pct"] = np.where(
        player_stats["Total_Runs"] > 0,
        player_stats["Boundary_Runs"] / player_stats["Total_Runs"] * 100,
        0.0
    ).round(1)

    # Q1: Top 10 Run Scorers
    q1 = player_stats.sort_values("Total_Runs", ascending=False).head(10)[
        ["Player", "Team", "Total_Runs", "Innings", "Total_Balls", "Fours", "Sixes", "Strike_Rate"]
    ]
    q1.to_csv(os.path.join(CSV_DIR, "Q1_Top10_Batsmen.csv"), index=False)

    plt.figure(figsize=(8.8, 4.9))
    pal = sns.color_palette("summer_r", len(q1))
    bars = plt.barh(q1["Player"][::-1], q1["Total_Runs"][::-1], color=pal, edgecolor="#064E3B", linewidth=0.4)
    plt.xlabel("Cumulative Runs Scored")
    plt.title("Q1: Top 10 Batsmen by Total Runs — T20 World Cup 2026")
    for b in bars:
        plt.text(b.get_width() + 5, b.get_y() + b.get_height()/2, f"{int(b.get_width())} runs", va="center", fontsize=8.8, fontweight="bold")
    plt.xlim(0, q1["Total_Runs"].max() * 1.22)
    save_chart("Q1_Top10_Batsmen.png")

    # Q2: Top 10 Strike Rate (min 50 balls)
    q2 = player_stats[player_stats["Total_Balls"] >= 50].sort_values("Strike_Rate", ascending=False).head(10)[
        ["Player", "Team", "Total_Runs", "Total_Balls", "Fours", "Sixes", "Strike_Rate"]
    ]
    q2.to_csv(os.path.join(CSV_DIR, "Q2_Top10_Strike_Rate.csv"), index=False)

    plt.figure(figsize=(8.8, 4.9))
    bars = plt.barh(q2["Player"][::-1], q2["Strike_Rate"][::-1], color=TEAL_DARK, alpha=0.9)
    plt.xlabel("Overall Strike Rate (Runs per 100 Balls, Min. 50 Balls)")
    plt.title("Q2: Top 10 Batters by Strike Rate (>= 50 Balls Faced)")
    for b in bars:
        plt.text(b.get_width() + 2.5, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontsize=8.8, fontweight="bold")
    plt.xlim(0, q2["Strike_Rate"].max() * 1.15)
    save_chart("Q2_Top10_Strike_Rate.png")

    # Q3: Most Fours and Sixes
    q3_4 = player_stats.sort_values("Fours", ascending=False).head(8)[["Player", "Team", "Fours"]]
    q3_6 = player_stats.sort_values("Sixes", ascending=False).head(8)[["Player", "Team", "Sixes"]]
    q3_4.to_csv(os.path.join(CSV_DIR, "Q3_Most_Fours.csv"), index=False)
    q3_6.to_csv(os.path.join(CSV_DIR, "Q3_Most_Sixes.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    b1 = ax1.barh(q3_4["Player"][::-1], q3_4["Fours"][::-1], color=EMERALD)
    ax1.set_title("Most Fours (Top 8)")
    ax1.set_xlabel("Fours Hit (4s)")
    for b in b1:
        ax1.text(b.get_width() + 0.5, b.get_y() + b.get_height()/2, f"{int(b.get_width())}", va="center", fontweight="bold")
    ax1.set_xlim(0, q3_4["Fours"].max() * 1.18)

    b2 = ax2.barh(q3_6["Player"][::-1], q3_6["Sixes"][::-1], color=GOLD)
    ax2.set_title("Most Sixes (Top 8)")
    ax2.set_xlabel("Sixes Hit (6s)")
    for b in b2:
        ax2.text(b.get_width() + 0.3, b.get_y() + b.get_height()/2, f"{int(b.get_width())}", va="center", fontweight="bold")
    ax2.set_xlim(0, q3_6["Sixes"].max() * 1.18)
    save_chart("Q3_Most_Fours_Sixes.png")

    # Q4: Team with Most Wins
    match_res = bat[["Date", "Team", "Vs", "Chase", "Win"]].drop_duplicates()
    q4 = match_res.groupby("Team", as_index=False).agg(
        Matches_Played=("Win", "count"),
        Wins=("Win", "sum")
    )
    q4["Win_Pct"] = (q4["Wins"] / q4["Matches_Played"] * 100).round(1)
    q4 = q4.sort_values(["Wins", "Win_Pct"], ascending=False)
    q4.to_csv(os.path.join(CSV_DIR, "Q4_Team_Wins.csv"), index=False)

    top_t = q4.head(12)
    plt.figure(figsize=(8.8, 4.9))
    bars = plt.barh(top_t["Team"][::-1], top_t["Wins"][::-1], color=sns.color_palette("BuGn", len(top_t)))
    plt.xlabel("Matches Won")
    plt.title("Q4: Total Match Wins by Team (Top 12)")
    for idx, b in enumerate(bars):
        pct = top_t["Win_Pct"].iloc[::-1].iloc[idx]
        plt.text(b.get_width() + 0.12, b.get_y() + b.get_height()/2, f"{int(b.get_width())} ({pct:.0f}%)", va="center", fontsize=8.5, fontweight="bold")
    plt.xlim(0, top_t["Wins"].max() + 1.8)
    save_chart("Q4_Team_Wins.png")

    # Q5: Highest Individual Score per Match
    idx_top = bat.groupby("Match_Key")["R"].idxmax()
    q5 = bat.loc[idx_top, ["Date", "Player", "Team", "Vs", "R", "B", "SR"]].sort_values("R", ascending=False).reset_index(drop=True)
    q5.to_csv(os.path.join(CSV_DIR, "Q5_Match_Top_Scorers.csv"), index=False)

    t10_scores = q5.head(10).copy()
    t10_scores["Match_Label"] = t10_scores["Player"] + " (" + t10_scores["Team"] + " vs " + t10_scores["Vs"] + ")"
    plt.figure(figsize=(9.2, 4.9))
    bars = plt.barh(t10_scores["Match_Label"][::-1], t10_scores["R"][::-1], color=CRIMSON, alpha=0.88)
    plt.xlabel("Runs Scored in Match")
    plt.title("Q5: Top 10 Highest Match-Leading Individual Scores")
    for b in bars:
        plt.text(b.get_width() + 1.5, b.get_y() + b.get_height()/2, f"{int(b.get_width())}", va="center", fontweight="bold")
    plt.xlim(0, t10_scores["R"].max() * 1.15)
    save_chart("Q5_Highest_Match_Scores.png")

    # Q6: Batting First vs Chasing
    inn = tbat.groupby(["Date", "Team", "Vs", "Chase", "Win"], as_index=False)["Total"].first()
    inn["Mode"] = inn["Chase"].map({0: "Batting First", 1: "Chasing"})
    q6 = inn.groupby("Mode", as_index=False).agg(
        Innings=("Total", "count"),
        Avg_Score=("Total", "mean"),
        Median_Score=("Total", "median"),
        Win_Rate_Pct=("Win", lambda s: s.mean() * 100)
    )
    q6["Avg_Score"] = q6["Avg_Score"].round(2)
    q6["Win_Rate_Pct"] = q6["Win_Rate_Pct"].round(2)
    q6.to_csv(os.path.join(CSV_DIR, "Q6_BatFirst_vs_Chasing.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    b1 = ax1.bar(q6["Mode"], q6["Avg_Score"], color=[FOREST, EMERALD], width=0.48)
    ax1.set_title("Average Team Innings Total")
    ax1.set_ylabel("Runs")
    for b in b1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 3, f"{b.get_height():.1f}", ha="center", fontweight="bold")
    ax1.set_ylim(0, q6["Avg_Score"].max() * 1.2)

    b2 = ax2.bar(q6["Mode"], q6["Win_Rate_Pct"], color=[GOLD, TEAL_DARK], width=0.48)
    ax2.set_title("Match Win Rate (%)")
    ax2.set_ylabel("Win Rate (%)")
    for b in b2:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", fontweight="bold")
    ax2.set_ylim(0, 100)
    save_chart("Q6_BatFirst_vs_Chasing.png")

    # Q7: Top 10 Bowlers (Wickets & Economy)
    q7 = bowl.groupby(["Bowler", "Team"], as_index=False).agg(
        Total_Wickets=("W", "sum"),
        Overs=("O", "sum"),
        Runs_Conceded=("R", "sum"),
        Avg_Econ=("Econ", "mean")
    )
    q7["Avg_Econ"] = q7["Avg_Econ"].round(2)
    q7 = q7.sort_values(["Total_Wickets", "Avg_Econ"], ascending=[False, True]).head(10)
    q7.to_csv(os.path.join(CSV_DIR, "Q7_Top10_Bowlers.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(9.2, 4.9))
    x = np.arange(len(q7))
    bars = ax1.bar(x, q7["Total_Wickets"], color=EMERALD, alpha=0.82, width=0.62, label="Total Wickets")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q7["Bowler"], rotation=28, ha="right", fontsize=8.8)
    ax1.set_ylabel("Total Wickets", color=FOREST, fontweight="bold")
    ax1.set_ylim(0, q7["Total_Wickets"].max() * 1.28)
    ax1.set_title("Q7: Top 10 Wicket-Takers & Mean Economy Rate")
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.35, f"{int(b.get_height())}", ha="center", fontweight="bold", color=CHARCOAL)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, q7["Avg_Econ"], color=CRIMSON, marker="D", markersize=6.5, linewidth=2.1, label="Avg Economy")
    ax2.set_ylabel("Avg Economy Rate (RPO)", color=CRIMSON, fontweight="bold")
    ax2.set_ylim(4.8, 9.6)
    ax2.grid(False)
    save_chart("Q7_Top10_Bowlers.png")

    # Q8: Boundary Runs & Strike Rate Comparison
    q8 = player_stats.sort_values("Boundary_Runs", ascending=False).head(10)
    q8.to_csv(os.path.join(CSV_DIR, "Q8_Boundary_Runs.csv"), index=False)

    qualified = player_stats[player_stats["Total_Balls"] >= 30].copy()
    top10_set = set(q8["Player"])
    qualified["Segment"] = qualified["Player"].apply(
        lambda p: "Top 10 Boundary Hitters" if p in top10_set else "Other Batters (>=30 Balls)"
    )
    sr_t10 = qualified[qualified["Segment"] == "Top 10 Boundary Hitters"]["Strike_Rate"].mean()
    sr_oth = qualified[qualified["Segment"] != "Top 10 Boundary Hitters"]["Strike_Rate"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    b1 = ax1.barh(q8["Player"][::-1], q8["Boundary_Runs"][::-1], color=FOREST)
    ax1.set_title("Top 10 Boundary Run Scorers (4s + 6s)")
    ax1.set_xlabel("Runs from Boundaries")
    for b in b1:
        ax1.text(b.get_width() + 3, b.get_y() + b.get_height()/2, f"{int(b.get_width())}", va="center", fontweight="bold")
    ax1.set_xlim(0, q8["Boundary_Runs"].max() * 1.18)

    sns.scatterplot(
        data=qualified, x="Boundary_Runs", y="Strike_Rate", hue="Segment",
        palette={"Top 10 Boundary Hitters": CRIMSON, "Other Batters (>=30 Balls)": SLATE},
        s=75, alpha=0.88, edgecolor="#FFFFFF", ax=ax2
    )
    ax2.set_title("Boundary Runs vs Overall Strike Rate")
    ax2.set_xlabel("Boundary Runs")
    ax2.set_ylabel("Strike Rate")
    ax2.legend(fontsize=8.3, frameon=True)
    save_chart("Q8_Boundary_Runs.png")

    # Q9: Composite Player Performance Score (Top 20)
    perf = player_stats[player_stats["Total_Balls"] >= 20].copy()
    perf["Performance_Score"] = (
        0.40 * normalize_minmax(perf["Total_Runs"]) +
        0.25 * normalize_minmax(perf["Strike_Rate"]) +
        0.15 * normalize_minmax(perf["Fours"]) +
        0.15 * normalize_minmax(perf["Sixes"]) +
        0.05 * normalize_minmax(perf["Total_Balls"])
    ) * 100
    perf["Performance_Score"] = perf["Performance_Score"].round(2)
    q9 = perf.sort_values("Performance_Score", ascending=False).head(20)
    q9.to_csv(os.path.join(CSV_DIR, "Q9_Top20_Performance_Score.csv"), index=False)

    plt.figure(figsize=(9.0, 5.5))
    bars = plt.barh(q9["Player"][::-1], q9["Performance_Score"][::-1], color=sns.color_palette("YlGn", 20))
    plt.xlabel("Weighted Performance Index (0–100)")
    plt.title("Q9: Top 20 Batsmen by Composite Performance Score")
    for b in bars:
        plt.text(b.get_width() + 0.8, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontsize=8.0, fontweight="bold")
    plt.xlim(0, 108)
    save_chart("Q9_Performance_Score.png")

    # Q10: Top 10 All-Rounders (Match Impact Score)
    bat_ar = bat.groupby(["Player", "Team"], as_index=False).agg(
        Runs=("R", "sum"), Balls=("B", "sum"),
        Boundaries=("Boundary_Runs", "sum"), Bat_Wins=("Win", "mean")
    )
    bat_ar["SR"] = np.where(bat_ar["Balls"] > 0, bat_ar["Runs"] / bat_ar["Balls"] * 100, 0.0)

    bowl_ar = bowl.groupby(["Bowler", "Team"], as_index=False).agg(
        Wickets=("W", "sum"), Overs=("O", "sum"),
        Econ=("Econ", "mean"), Bowl_Wins=("Win", "mean")
    ).rename(columns={"Bowler": "Player"})

    ar = pd.merge(bat_ar, bowl_ar, on=["Player", "Team"], how="inner")
    ar = ar[(ar["Balls"] >= 15) & (ar["Overs"] >= 3)].copy()
    ar["Win_Ratio"] = (ar["Bat_Wins"] + ar["Bowl_Wins"]) / 2.0
    ar["Impact_Score"] = (
        0.25 * normalize_minmax(ar["Runs"]) +
        0.25 * normalize_minmax(ar["Wickets"]) +
        0.15 * normalize_minmax(ar["SR"]) +
        0.15 * (1 - normalize_minmax(ar["Econ"])) +
        0.10 * normalize_minmax(ar["Boundaries"]) +
        0.10 * normalize_minmax(ar["Win_Ratio"])
    ) * 100
    ar["Impact_Score"] = ar["Impact_Score"].round(2)
    ar["SR"] = ar["SR"].round(1)
    ar["Econ"] = ar["Econ"].round(2)
    q10 = ar.sort_values("Impact_Score", ascending=False).head(10)
    q10.to_csv(os.path.join(CSV_DIR, "Q10_Top10_AllRounders.csv"), index=False)

    plt.figure(figsize=(8.8, 4.8))
    bars = plt.barh(q10["Player"][::-1], q10["Impact_Score"][::-1], color=sns.color_palette("viridis_r", 10))
    plt.xlabel("All-Round Match Impact Score (0–100)")
    plt.title("Q10: Top 10 All-Round Performers — Match Impact Score")
    for b in bars:
        plt.text(b.get_width() + 0.8, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}", va="center", fontweight="bold")
    plt.xlim(0, 100)
    save_chart("Q10_Top10_AllRounders.png")

    # Export multi-sheet Excel report
    with pd.ExcelWriter(REPORT_XLSX, engine="openpyxl") as writer:
        q1.to_excel(writer, sheet_name="Q1_Top_Batsmen", index=False)
        q2.to_excel(writer, sheet_name="Q2_Strike_Rate", index=False)
        q3_4.to_excel(writer, sheet_name="Q3_Most_Fours", index=False)
        q3_6.to_excel(writer, sheet_name="Q3_Most_Sixes", index=False)
        q4.to_excel(writer, sheet_name="Q4_Team_Wins", index=False)
        q5.to_excel(writer, sheet_name="Q5_Match_Top_Scorers", index=False)
        q6.to_excel(writer, sheet_name="Q6_BatFirst_vs_Chase", index=False)
        q7.to_excel(writer, sheet_name="Q7_Top_Bowlers", index=False)
        q8.to_excel(writer, sheet_name="Q8_Boundary_Runs", index=False)
        q9.to_excel(writer, sheet_name="Q9_Performance_Score", index=False)
        q10.to_excel(writer, sheet_name="Q10_AllRounders", index=False)

    best_econ_t10 = q7.sort_values("Avg_Econ", ascending=True).iloc[0]
    summary = {
        "bat_rows": int(len(bat)),
        "bowl_rows": int(len(bowl)),
        "teams": int(bat["Team"].nunique()),
        "matches": int(bat["Match_Key"].nunique()),
        "q1_top": q1.iloc[0].to_dict(),
        "q1_top3": q1.head(3)[["Player", "Team", "Total_Runs", "Strike_Rate"]].to_dict("records"),
        "q2_top": q2.iloc[0].to_dict(),
        "q2_top3": q2.head(3)[["Player", "Team", "Total_Runs", "Total_Balls", "Strike_Rate"]].to_dict("records"),
        "q3_fours_top": q3_4.iloc[0].to_dict(),
        "q3_fours_2": q3_4.iloc[1].to_dict(),
        "q3_sixes_top": q3_6.iloc[0].to_dict(),
        "q3_sixes_2": q3_6.iloc[1].to_dict(),
        "q4_top": q4.iloc[0].to_dict(),
        "q4_top3": q4.head(3).to_dict("records"),
        "q5_top": q5.iloc[0].to_dict(),
        "q5_total_matches": int(len(q5)),
        "q5_centuries": int((bat["R"] >= 100).sum()),
        "q6": q6.to_dict("records"),
        "q7_top": q7.iloc[0].to_dict(),
        "q7_top4": q7.head(4)[["Bowler", "Team", "Total_Wickets", "Avg_Econ"]].to_dict("records"),
        "q7_tightest_econ": best_econ_t10[["Bowler", "Team", "Total_Wickets", "Avg_Econ"]].to_dict(),
        "q8_top": q8.iloc[0].to_dict(),
        "q8_sr_top10": round(float(sr_t10), 2),
        "q8_sr_other": round(float(sr_oth), 2),
        "q9_top3": q9.head(3)[["Player", "Team", "Total_Runs", "Strike_Rate", "Performance_Score"]].to_dict("records"),
        "q10_top3": q10.head(3)[["Player", "Team", "Runs", "Wickets", "Impact_Score"]].to_dict("records"),
    }
    with open(os.path.join(BASE_DIR, "outputs", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Cricket analysis done | Matches:", summary["matches"], "| Centuries:", summary["q5_centuries"], "| Tightest Econ in Top 10:", summary["q7_tightest_econ"])


if __name__ == "__main__":
    run_analysis()
