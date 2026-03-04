from statsmodels.tsa.holtwinters import ExponentialSmoothing

class ExponentialSmoothingModel:
    def __init__(self, trend=None, seasonal=None):
        self.trend = trend
        self.seasonal = seasonal
    
    def fit(self, data):
        self.model = ExponentialSmoothing(data, trend=self.trend, seasonal=self.seasonal)
        self.model_fit = self.model.fit()
    
    def forecast(self, steps):
        return self.model_fit.forecast(steps=steps)