from .arima import ARIMA
from .exponential_smoothing import ExponentialSmoothing

MODELS = {
    'arima': ARIMA,
    'exponential_smoothing': ExponentialSmoothing
}

def get_model(model_name):
    return MODELS.get(model_name)
