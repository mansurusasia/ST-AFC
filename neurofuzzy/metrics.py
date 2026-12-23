import numpy as np


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def report(y, yhat) -> dict:
    return {"MAPE_%": mape(y, yhat), "RMSE": rmse(y, yhat), "MAE": mae(y, yhat)}
