import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import warnings
from Power_Features import Create_Features, Future_Features
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.simplefilter("ignore")

def Differentiate_Prices(data, numb_of_diff):
    data_diff = data.copy()
    for x in range(numb_of_diff):
        data_diff = data_diff.diff(1).dropna()
    return data_diff

def Train_Test_Split_Data(data,size):
    data_train = data[:-size]
    data_test = data[-size:]
    return data_train, data_test

def integrate(data,original_data,d):

    assert d == 0 or d == 1
    first_value = original_data.iloc[0]

    if d == 0:
        return data
    else:
        for x in range(d):
            data = data.cumsum() + first_value
            return data

def Stationarity_ARIMA(data, Price_Column_Name, Confidence_Interval):
    data = data[[Price_Column_Name]]
    # Confidence_Interval = 0.05

    Diff = 0

    while True:
        result = adfuller(data)

        # If adf stat is negative then data is stationary, if p-value is less than confidence level then data is stationary
        # You want stationary data otherwise you need to differentiate
        print(f'ADF Statistic: {result[0]}')
        print(f'p-value: {result[1]}')

        # If ADF > 0 or p-value > confidence then non-stationary and needs to be differentiated
        if result[0] > 0 or result[1] > Confidence_Interval:
            # Differentiate data if non-stationary
            data = data.diff(1).dropna()
            Diff += 1
        else:
            break

    # If there are periodic spikes or peaks in both ACF/PACF plots then there is seasonality

    # ACF Plot
    # Gradual decay indicated stationarity, sharp decay indicates non-stationarity
    fig, ax1 = plt.subplots(figsize=(10, 4))
    plot_acf(data[Price_Column_Name].tolist(), ax=ax1, lags=500)  # Adjust 'lags' as needed
    plt.title('Autocorrelation Function (ACF Plot)')
    plt.show()

    # PACF Plot
    # Sharp cut-off suggest stationarity, gradual decay indicates non-stationarity
    fig, ax2 = plt.subplots(figsize=(10, 4))
    plot_pacf(data[Price_Column_Name].tolist(), ax=ax2, lags=20)  # Adjust 'lags' as needed
    plt.title('Partial Autocorrelation Function (PACF Plot)')
    plt.show()

    # To identify r, this is order of differencing to make series stationary, if stationary at start then 0
    # To identify p, lag where PACF drops significantly to zero indicates AR order (p)
    # To identify q, lag where ACF drops significantly to zero indicates MA order (q)

    return Diff

def Return_Results_df(df,dates,Price_Column_Rename):

    forecast_test = pd.DataFrame(df)
    forecast_test = forecast_test.reset_index()
    forecast_test['DateTime'] = dates
    forecast_test = forecast_test.drop(columns=['index'])
    forecast_test = forecast_test.set_index('DateTime')
    forecast_test = forecast_test.rename(columns={forecast_test.columns[0]:Price_Column_Rename})
    return forecast_test


def ARIMA_Forecast(data, Price_Column_Name, dataset_size_days, p, d, q):

    size = dataset_size_days * 48
    data = data[[Price_Column_Name]]

    assert d >= 0

    if d > 0:
        data1 = Differentiate_Prices(data,d)
    else:
        data1 = data.copy()

    data_train, data_test = Train_Test_Split_Data(data,size)
    data1_train, data1_test = Train_Test_Split_Data(data1,size)

    model = ARIMA(data1_train[Price_Column_Name], order=(p, d, q))
    results = model.fit()

    # Forecast future values (change 'steps' to the desired forecast horizon)
    forecast_steps = size
    forecast_test = results.forecast(steps=forecast_steps)

    ARIMA_Test_df = Return_Results_df(forecast_test, data1_test.index, Price_Column_Name)
    ARIMA_Test_df = integrate(ARIMA_Test_df, data_test, d)

    MAE = mean_absolute_error(data1_test[data_test.columns[0]].to_list(), ARIMA_Test_df[ARIMA_Test_df.columns[0]].to_list())
    print(f"Mean Absolute Error for ARIMA Test: {MAE}")

    model2 = ARIMA(data1[Price_Column_Name], order=(p, d, q))
    results2 = model2.fit()

    forecast_predictions = results2.forecast(steps=forecast_steps)
    ARIMA_Forecast_df = Return_Results_df(forecast_predictions, (Future_Features_df.iloc[:size]).index,
                                                Price_Column_Name)

    ARIMA_Forecast_df = integrate(ARIMA_Forecast_df, data_test, d)

    # Plot the original data and forecast
    plt.figure(figsize=(10, 6))

    plt.plot(data_test[data_test.columns[0]])
    plt.plot(ARIMA_Test_df[ARIMA_Test_df.columns[0]])
    plt.plot(ARIMA_Forecast_df[ARIMA_Forecast_df.columns[0]])

    plt.xlabel('Date')
    plt.ylabel(f'{Price_Column_Name} (£/MWh)')
    plt.title(f'ARIMA Forecast for {Price_Column_Name}')
    plt.legend([f'Actual {Price_Column_Name}', f'Test {Price_Column_Name}', f'{Price_Column_Name} Predictions'],
               loc='lower right')
    plt.show()

    return ARIMA_Forecast_df


def SARIMAX_Forecast(data, Price_Column_Name, dataset_size_days, p, d, q, s):

    size = dataset_size_days * 48
    data = data[[Price_Column_Name]]

    assert d >= 0

    if d > 0:
        data1 = Differentiate_Prices(data, d)
    else:
        data1 = data.copy()

    data_train, data_test = Train_Test_Split_Data(data, size)
    data1_train, data1_test = Train_Test_Split_Data(data1, size)

    # p,d,q are the same as before however S is seasonality, e.g. 12 for monthly data with yearly seasonalility
    model = SARIMAX(data1_train[Price_Column_Name], order=(p, d, q), seasonal_order=(p, d, q, s))
    results = model.fit(disp=0)

    # Forecast future values (change 'steps' to the desired forecast horizon)
    forecast_steps = size
    forecast_test = results.forecast(steps=forecast_steps)

    SARIMAX_Test_df = Return_Results_df(forecast_test, data_test.index, Price_Column_Name)

    SARIMAX_Test_df = integrate(SARIMAX_Test_df,data_test,d)

    MAE = mean_absolute_error(data1_test[data1_test.columns[0]].to_list(), SARIMAX_Test_df[SARIMAX_Test_df.columns[0]].to_list())
    print(f"Mean Absolute Error for SARIMA Test: {MAE}")

    model2 = SARIMAX(data1[Price_Column_Name], order=(p, d, q), seasonal_order=(p, d, q, s))
    results2 = model2.fit(disp=0)

    forecast_predictions = results2.forecast(steps=forecast_steps)

    SARIMAX_Forecast_df = Return_Results_df(forecast_predictions, (Future_Features_df.iloc[:size]).index,
                                                 Price_Column_Name)

    SARIMAX_Forecast_df = integrate(SARIMAX_Forecast_df,data_test,d)

    # Plot the original data and forecast
    plt.figure(figsize=(10, 6))

    plt.plot(data_test[data_test.columns[0]])
    plt.plot(SARIMAX_Test_df[SARIMAX_Test_df.columns[0]])
    plt.plot(SARIMAX_Forecast_df[SARIMAX_Forecast_df.columns[0]])

    plt.xlabel('Date')
    plt.ylabel(f'{Price_Column_Name} (£/MWh)')
    plt.title(f'SARIMA Forecast for {Price_Column_Name}')
    plt.legend([f'Actual {Price_Column_Name}', f'Test {Price_Column_Name}', f'{Price_Column_Name} Predictions'],
               loc='lower right')
    plt.show()

    return SARIMAX_Forecast_df

def SARIMA_Forecast(data, Price_Column_Name, dataset_size_days, p, d, q, s):

    size = dataset_size_days * 48
    data = data[[Price_Column_Name]]

    assert d >= 0

    if d > 0:
        data1 = Differentiate_Prices(data, d)
    else:
        data1 = data.copy()

    data_train, data_test = Train_Test_Split_Data(data, size)
    data1_train, data1_test = Train_Test_Split_Data(data1, size)

    # p,d,q are the same as before however S is seasonality, e.g. 12 for monthly data with yearly seasonalility
    model = SARIMAX(data1_train[Price_Column_Name], order=(p, d, q), seasonal_order=(p, d, q, s))
    results = model.fit(disp=0)

    # Forecast future values (change 'steps' to the desired forecast horizon)
    forecast_steps = size
    forecast_test = results.forecast(steps=forecast_steps)

    SARIMA_Test_df = Return_Results_df(forecast_test, data_test.index, Price_Column_Name)

    SARIMA_Test_df = integrate(SARIMA_Test_df,data_test,d)

    MAE = mean_absolute_error(data1_test[data1_test.columns[0]].to_list(), SARIMA_Test_df[SARIMA_Test_df.columns[0]].to_list())
    print(f"Mean Absolute Error for SARIMA Test: {MAE}")

    model2 = SARIMAX(data1[Price_Column_Name], order=(p, d, q), seasonal_order=(p, d, q, s))
    results2 = model2.fit(disp=0)

    forecast_predictions = results2.forecast(steps=forecast_steps)

    SARIMA_Forecast_df = Return_Results_df(forecast_predictions, (Future_Features_df.iloc[:size]).index,
                                                 Price_Column_Name)

    SARIMA_Forecast_df = integrate(SARIMA_Forecast_df,data_test,d)

    # Plot the original data and forecast
    plt.figure(figsize=(10, 6))

    plt.plot(data_test[data_test.columns[0]])
    plt.plot(SARIMA_Test_df[SARIMA_Test_df.columns[0]])
    plt.plot(SARIMA_Forecast_df[SARIMA_Forecast_df.columns[0]])

    plt.xlabel('Date')
    plt.ylabel(f'{Price_Column_Name} (£/MWh)')
    plt.title(f'SARIMA Forecast for {Price_Column_Name}')
    plt.legend([f'Actual {Price_Column_Name}', f'Test {Price_Column_Name}', f'{Price_Column_Name} Predictions'],
               loc='lower right')
    plt.show()

    return SARIMA_Forecast_df

def VARMAX_Forecast(data, Price_Column_Name, dataset_size_days, p, d, q):
    size = dataset_size_days * 48
    data = data[[Price_Column_Name,'Settlement Period','2_week_lag']]

    assert d >= 0

    if d > 0:
        data1 = Differentiate_Prices(data, d)
    else:
        data1 = data.copy()

    data_train, data_test = Train_Test_Split_Data(data, size)
    data1_train, data1_test = Train_Test_Split_Data(data1, size)

    # p,d,q are the same as before however S is seasonality, e.g. 12 for monthly data with yearly seasonalility
    model = VARMAX(pd.DataFrame(data1_train), order=(p, q))
    results = model.fit()

    # Forecast future values (change 'steps' to the desired forecast horizon)
    forecast_steps = size
    forecast_test = results.forecast(steps=forecast_steps)

    VARMAX_Test_df = Return_Results_df(forecast_test, data_test.index, Price_Column_Name)

    VARMAX_Test_df = integrate(VARMAX_Test_df, data_test, d)

    MAE = mean_absolute_error(data1_test[data1_test.columns[0]].to_list(),
                              VARMAX_Test_df[VARMAX_Test_df.columns[0]].to_list())

    print(f"Mean Absolute Error for VARMAX Test: {MAE}")

    model2 = VARMAX(data1, order=(p, q))
    results2 = model2.fit()

    forecast_predictions = results2.forecast(steps=forecast_steps)

    VARMAX_Forecast_df = Return_Results_df(forecast_predictions, (Future_Features_df.iloc[:size]).index,
                                           Price_Column_Name)

    VARMAX_Forecast_df = integrate(VARMAX_Forecast_df, data_test, d)

    # Plot the original data and forecast
    plt.figure(figsize=(10, 6))

    plt.plot(data_test[data_test.columns[0]])
    plt.plot(VARMAX_Test_df[VARMAX_Test_df.columns[0]])
    plt.plot(VARMAX_Forecast_df[VARMAX_Forecast_df.columns[0]])

    plt.xlabel('Date')
    plt.ylabel(f'{Price_Column_Name} (£/MWh)')
    plt.title(f'VARMAX Forecast for {Price_Column_Name}')
    plt.legend([f'Actual {Price_Column_Name}', f'Test {Price_Column_Name}', f'{Price_Column_Name} Predictions'],
               loc='lower right')
    plt.show()

    return VARMAX_Forecast_df

if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"
    Imb_Zema_Curve = "EU.EL.ALL.ELEXON.SBP.SPOT"
    APX_Zema_Curve = "EU.EL.UK.APX.RPD.FD"

    #Imb_Features = Create_Features(Imb_Zema_Curve, "DIV_PRICE", "Imbalance Price")
    #APX_Features = Create_Features(APX_Zema_Curve, "PRICE", "APX Price")

    #N2EX_Features = Create_Features(N2EX_Zema_Curve, "PRICE", "N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)
    #print(N2EX_Features)

    #Future_Features_df = Future_Features(N2EX_Zema_Curve,'PRICE','2_week_lag')
    #Future_Features_df.to_csv('FutFeats.csv')
    Future_Features_df = pd.read_csv('FutFeats.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)
    #print(Future_Features_df)

    d = Stationarity_ARIMA(N2EX_Features,'N2EX Price', 0.05)
    print(f"Differencing needed to obtain staionarity of data: {d}")

    ARIMA_Forecast(N2EX_Features, 'N2EX Price', 7,2,1,2)

    SARIMA_Forecast(N2EX_Features, 'N2EX Price', 7,2,1,2,4)

    SARIMAX_Forecast(N2EX_Features, 'N2EX Price', 7,2,1,2,4)

    VARMAX_Forecast(N2EX_Features, 'N2EX Price', 7,1,1,1)

