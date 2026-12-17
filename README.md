# Case Study No. 50: Ride Demand Features (Mumbai Ride-Hailing Platform)

**Student:** Pratik Swain | **Roll No.:** 150096725184 | **Batch:** Sam Altman  
**Course:** Machine Learning Fundamentals (Semester III), ITM Skills University

---

## Minimal Project Structure (`ml project/`)

```text
ml project/
├── .streamlit/config.toml                       # Streamlit config
├── .venv/                                       # Project virtual environment
├── data/
│   ├── mumbai_ride_demand_raw.csv               # Raw Mumbai dataset (43,440 rows)
│   ├── train.csv                                # 80% chronological train split (33,410 rows)
│   ├── test.csv                                 # 20% chronological test split (8,350 rows)
│   └── worked_example_5_records.csv             # Five worked records R1–R5
├── outputs/
│   ├── model_artifacts.pkl                      # Trained 20-tree Random Forest (13 features)
│   └── ablation_results.csv                     # 5-stage 80:20 ablation experiment results
├── ml_models.py                                 # Mumbai zones, hotspots, Haversine & 13-feature helper (60 lines)
├── train_and_evaluate.py                        # Minimal scikit-learn training & 80:20 evaluation script
├── app.py                                       # Minimal 3-tab Streamlit demo application
├── Case50_Ride_Demand_Features_Report_Final.pdf  # 8-page audited Solution Report (PDF)
├── Case50_Ride_Demand_Features_Report_Final.docx # Audited Solution Report (Word)
├── Case50_Ride_Demand_Features_Presentation.pptx # 12-slide presentation deck
├── requirements.txt                             # numpy, pandas, matplotlib, scikit-learn, streamlit
├── run_app.sh                                   # One-command launcher (macOS / Linux)
└── run_app.bat                                  # One-command launcher (Windows)
```

---

## How to Run (One Command)

- **macOS / Linux:** `./run_app.sh`
- **Windows:** Double-click `run_app.bat`
- **Retrain Model (~3 seconds):** `.venv/bin/python train_and_evaluate.py`
