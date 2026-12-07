# An Explainable Deep Learning Framework for Division-wise Dengue Forecasting in Bangladesh Using Climate and Surveillance Data

Final Year Design Project (CSE 400), Department of Computer Science and Engineering, University of Asia Pacific (UAP), 2026.

**Team:** Md. Shahid Al Mamim (22201181), Lubna Akter (22201219), Hridita Lasker (22201184)
**Supervisor:** Sadia Jahangir Safa, Assistant Professor
**Co-supervisor:** Zaima Sartaj Taheri, Lecturer

## Overview

The framework forecasts next-month dengue cases for each of the eight administrative divisions of Bangladesh and explains every forecast. It combines:

- daily dengue surveillance reports from the Directorate General of Health Services (DGHS), August 2019 to July 2026;
- daily climate data from NASA POWER (eight variables per division);
- division-level demographics from the BBS Population and Housing Census 2022.

Seven models are compared under a chronological split: two XGBoost benchmarks and five deep sequence models (LSTM, GRU, CNN-LSTM, Attention-LSTM, Attention-ConvLSTM) that read the previous six months. The GRU is the final model (test R² = 0.926, MAE = 247 cases) and is stable across five random seeds. Explanations use SHAP, attention weights, permutation importance, and occlusion. A Streamlit application shows each forecast with its explanation.

## Repository structure

```
Raw Datasets/      DGHS workbook (xlsx) and 8 NASA POWER CSV files
Merging Scripts/   01_clean_dengue.py, 02_clean_weather.py, 03_merge_final.py,
                   04_build_monthly.py, 05_feature_engineering.py, run_all.py
Datasets/          dengue_daily_clean.csv, weather_daily_clean.csv,
                   final_combined_dataset.csv, Final_Monthly_Dataset.csv,
                   Monthly_Features_Full.csv, Model_Ready_Dataset.csv
Models/            data_utils.py, sequence_utils.py, dl_common.py,
                   train_xgboost.py, train_lstm.py, train_gru.py,
                   train_cnn_lstm.py, train_attention_lstm.py,
                   train_attention_convlstm.py, compare_all_models.py,
                   explain_gru.py, run_all_dl.py, results/<model>/
Website/           app.py (Streamlit demo), requirements.txt
```

## How to reproduce

```bash
pip install pandas numpy scikit-learn xgboost tensorflow shap matplotlib openpyxl streamlit joblib

python "Merging Scripts/run_all.py"     # clean, merge, aggregate, build features
python Models/train_xgboost.py          # XGBoost benchmarks and outbreak classifier
python Models/run_all_dl.py             # five deep learning models
python Models/explain_gru.py            # permutation importance of the final GRU
```

## Run the demo application

```bash
cd Website
pip install -r requirements.txt
streamlit run app.py
```

## Data sources

- DGHS Daily Dengue Status Report: https://old.dghs.gov.bd/index.php/bd/home/5200-daily-dengue-status-report
- NASA POWER Data Access Viewer: https://power.larc.nasa.gov/data-access-viewer/
- Bangladesh Bureau of Statistics, Population and Housing Census 2022: https://bbs.gov.bd/

All data are publicly released and aggregated to division level; no individual can be identified.

## Note

This is an academic project. The forecasts are meant as decision support and are not medical advice.
