from chrono_forecaster.models import get_model
import pandas as pd

if __name__ == '__main__':
    # Load data
    data = pd.read_csv('data.csv', index_col='date', parse_dates=['date'])

    # Select model
    model_name = 'arima'
    model = get_model(model_name)(p=1, d=1, q=1)

    # Fit model
    model.fit(data['value'])

    # Forecast
    forecast = model.forecast(steps=30)
    print(forecast)
