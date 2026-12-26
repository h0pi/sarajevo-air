# Sarajevo Air: PM2.5 forecast for the next 3 days

Sarajevo sits in a valley, and in winter cold air gets trapped under warm air and holds the smoke down. This project predicts the daily average of PM2.5 for today, tomorrow and the day after, every day shortly after midnight.

**Live: [ammarhopovac.com/sarajevo-air](https://ammarhopovac.com/sarajevo-air/)**

## Results

Trained on data up to September 2025. Tested once on later days, October to March only, using the weather **forecasts** that were available at the time. Average error (MAE) in µg/m³, lower is better:

| | Today | Tomorrow | Day after |
|---|---|---|---|
| **This model** | **11.3** | **18.5** | **21.1** |
| Same as yesterday | 16.9 | 24.4 | 25.6 |
| CAMS (European model) | 22.8 | 22.6 | 22.7 |
| R² of this model | 0.77 | 0.40 | 0.28 |

Days above 75 µg/m³: caught 25 of 29, 29 of 30 and 28 of 30, with 10, 24 and 23 false alarms.

Limits: the test has only about 200 days, about 30 of them heavily polluted. For tomorrow and the day after the model warns too often. The CAMS archive shows the same error for all three days, so it probably holds only its freshest forecast and may look better here than it would live.

![Weather and pollution](analysis/4_vrijeme.png)

*Winter days: average PM2.5 by strength of inversion, wind and precipitation (chart labels are in Bosnian).*

## How it works

- **Pollution:** hourly PM2.5 from the US Embassy monitor in Sarajevo, 2018 to now. Error codes and isolated spikes are removed, and a day counts only with at least 18 measured hours.
- **Weather:** ECMWF 9 km model. The coarser ERA5 data could not see the temperature inversion between the city and the mountain.
- **Model:** average of LightGBM and Random Forest, one model per day ahead. It was chosen on the seasons 2021/22 to 2024/25, always training on the past and checking on the next season.
- **Automation:** GitHub Actions makes a new forecast every night and adds new measurements to the training data every Monday. The page in `docs/` only reads the result.
- **Inputs:** recent PM2.5, weather on the target day and the days in between, and the calendar.

## Run it

```
pip install -r requirements.txt
python src/download_pm.py
python src/download_weather.py
python src/build_dataset.py
python src/eda.py
python src/select_model.py
python src/final_test.py
```

The downloads fetch the newest data, so results can shift slightly.

## Data sources

- PM2.5: AirNow / US Department of State, through [OpenAQ](https://openaq.org). Preliminary data, not fully verified.
- Weather and CAMS: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), based on ECMWF and Copernicus Atmosphere Monitoring Service data. Aggregated to daily values here.

This is a personal project, not an official air quality warning.
