from statsmodels.tsa.arima.model import ARIMA

class ARIMAModel:
    def __init__(self, order):
        self.order = order
    
    def fit(self, data):
        self.model = ARIMA(data, order=self.order)
        self.model_fit = self.model.fit()
    
    def forecast(self, steps):
        return self.model_fit.forecast(steps=steps)