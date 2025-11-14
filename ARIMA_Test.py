import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import warnings
from Power_Features import Create_Features, Future_Features
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.simplefilter("ignore")

if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"
    Imb_Zema_Curve = "EU.EL.ALL.ELEXON.SBP.SPOT"
    APX_Zema_Curve = "EU.EL.UK.APX.RPD.FD"

    #N2EX_Features = Create_Features(N2EX_Zema_Curve, "PRICE", "N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)
    print(N2EX_Features[N2EX_Features.columns[4]][-24:])

    model = ARIMA(N2EX_Features[N2EX_Features.columns[4]], order=(2,1,2))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=24)
    print(forecast)

    #SARIMA
    model2 = SARIMAX(N2EX_Features[N2EX_Features.columns[4]], order=(2, 1, 2), seasonal_order=(2, 1, 2, 24))
    results2 = model2.fit(disp=0)
    forecast_predictions = results2.forecast(steps=24)
    print(forecast_predictions)

    exog_data = N2EX_Features.copy()
    exog_data = N2EX_Features.drop(columns=N2EX_Features.columns[4])
    print(exog_data)

    #SARIMAX
    model3 = SARIMAX(N2EX_Features[N2EX_Features.columns[4]], order=(2, 1, 2), seasonal_order=(2, 1, 2, 24), exog=exog_data,
                     enforce_stationarity=False, enforce_invertibility=False)
    results3 = model3.fit(disp=0)
    forecast_predictions3 = results3.forecast(steps=24, exog=exog_data[-24:])
    print(forecast_predictions3)

    #VARMAX
    model4 = VARMAX(N2EX_Features[N2EX_Features.columns[4]], order=(2, 1, 2), exog=exog_data,
                    enforce_stationarity=False, enforce_invertibility=False)
    results4 = model4.fit(disp=0)
    forecast_predictions4 = results4.forecast(steps=24)
    print(forecast_predictions4)

