import numpy as np

def mean_squared_error(y_true,y_predicted):
    mse = np.mean((y_true - y_predicted)**2)
    return mse

def mean_absolute_error(y_true,y_predicted):
    mae = np.mean(np.abs(y_true - y_predicted))
    return mae

