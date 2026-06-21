import pandas as pd
from statsmodels.tsa.arima.model import ARIMA as stats_arima

class ARIMA:
    def __init__(self, p, d, q):
        self.p = p
        self.d = d
        self.q = q
        self.model = None

    def fit(self, data):
        self.model = stats_arima(data, order=(self.p, self.d, self.q))
        self.model_fit = self.model.fit()

    def forecast(self, steps):
        if self.model_fit:
            return self.model_fit.forecast(steps=steps)
        else:
            raise Exception('Model not fitted yet')
