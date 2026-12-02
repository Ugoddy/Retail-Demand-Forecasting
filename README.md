# Retail Sales & Demand Forecasting Using Machine Learning

Forecasting 28 days of daily FOODS sales for 14,370 Walmart item-store combinations (M5 dataset) to improve inventory planning, with an interactive Streamlit dashboard.

**Status:** deployment in progress. Full documentation coming soon.

## Run the app locally
```bash
python3 -m pip install -r app/requirements.txt
python3 -m streamlit run app/streamlit_app.py
```

## Run with Docker
```bash
docker build -t retail-forecast-app .
docker run -p 8501:8501 retail-forecast-app
```

Data: [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle, non-commercial use). Raw data is not included in this repository.
