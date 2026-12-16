# Smart rain protection - final examination project (group IT3-2404cs)

Part I (simulation of sensors and controller): `simulation.py`, ESP32 firmware `sketch.ino`
Part II (machine learning on real data): `ml_pipeline.py`, `ablation.py`

Dataset (not included, 14 MB): weatherAUS.csv, Australian Bureau of Meteorology via Kaggle
https://www.kaggle.com/jsphyg/weather-dataset-rattle-package
Mirror used: https://raw.githubusercontent.com/acakin/weatherAUS/master/weatherAUS.csv

Run (Python 3, pandas, scikit-learn, matplotlib, seaborn):
    curl -L -o weatherAUS.csv https://raw.githubusercontent.com/acakin/weatherAUS/master/weatherAUS.csv
    python ml_pipeline.py     # ~2 min, figures in figs/, results.json
    python ablation.py
    python simulation.py      # ~1 min, sim_results.json
