# Project-Based Learning — Data Analysis & Machine Learning Lab

**Student Name:** Aniruddha Jana  
**Student ID:** BWU/BCA/24/432  
**Program:** BCA — Brainware University  

---

## Project Summary

This repository contains the complete source code, raw datasets, generated high-resolution charts, CSV summary tables, multi-sheet Excel reports, and the unified **46-slide presentation deck** covering all **30 Project-Based Learning (PBL) analytical questions**:

1. **Cricket (`Cricket/`)** — T20 World Cup 2026 Match Results (`Batting`, `TeamBat`, `Bowling`)
2. **Mobile Sales (`Mobile_Sales/`)** — Smartphone Market Dataset (3,114 listings, 17 brands)
3. **Fast Food (`Fast_Food/`)** — Fast Food Nutritional Dataset (515 menu items, 8 chains)

---

## Folder Structure

```text
Project-Based-Learning/
├── Project_Based_Learning_Aniruddha_Jana_BWU_BCA_24_432.pptx        # Combined 46-slide presentation (all 3 datasets)
├── README.md
├── requirements.txt
├── .gitignore
├── Cricket/
│   ├── MatchResults_refined_cleaned_2026_T20_World_Cup.xlsx
│   ├── teams_clean.csv
│   ├── t20_cricket_analysis.py
│   └── outputs/
│       ├── Cricket_Analysis_Report.xlsx
│       ├── charts/
│       └── csv/
├── Mobile_Sales/
│   ├── mobile_sales.xlsx
│   ├── smartphone_market_analysis.py
│   └── outputs/
│       ├── Mobile_Sales_Analysis_Report.xlsx
│       ├── charts/
│       └── csv/
└── Fast_Food/
    ├── fastfood.csv
    ├── fastfood_nutrition_analysis.py
    └── outputs/
        ├── FastFood_Analysis_Report.xlsx
        ├── charts/
        └── csv/
```

---

## Headline Results

- **Cricket (Q1–Q10):** Sahibzada Farhan led runs (383), fours (37), sixes (18), and Performance Score (92.15). South Africa won all 6 matches (100%). Hardik Pandya ranked #1 All-Rounder (75.1 Impact Score).
- **Mobile Sales (Q1–Q10):** Samsung led listings (719; 23.09%). Apple led mean price (₹81,986) and rating (4.519★). Random Forest Classifier (80/20 split, 250 trees) achieved **81.7% accuracy** (F1: **85.08%**) identifying 'Good Product' phones (Rating >= 4.3).
- **Fast Food (Q1–Q10):** Taco Bell carried the largest menu (115 items). Parsed 64 true salads (33.6% lower calories than non-salads). Chick-fil-A topped protein density (8.25g/100kcal); Subway ranked #1 Healthiest Overall Menu (66.3/100).

---

## Reproducing Outputs Locally

```bash
pip install -r requirements.txt
python Cricket/t20_cricket_analysis.py
python Mobile_Sales/smartphone_market_analysis.py
python Fast_Food/fastfood_nutrition_analysis.py
```
