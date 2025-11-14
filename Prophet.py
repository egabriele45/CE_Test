from prophet import Prophet
import pandas as pd
from prophet.diagnostics import cross_validation, performance_metrics
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import warnings
from Power_Features import Create_Features, Future_Features
import numpy as np


warnings.simplefilter("ignore")

# Prophet Method for Time Series Forecasting
def Prophet_Base(data, Price_Column_Name, future_features, dataset_size_days, train_test_split_ratio):

    Y = data[Price_Column_Name]
    size = dataset_size_days * 48
    Y = Y[-size:]

    Y = Y.reset_index()
    Y = Y.rename(columns={Y.columns[0]: 'ds', Y.columns[1]: 'y'})

    total_samples = len(Y)
    split_index = int(train_test_split_ratio * total_samples)

    Y_train = Y[:split_index]
    Y_test = Y[split_index:]

    model = Prophet(daily_seasonality=True)

    model.fit(Y_train)

    future = Y_test.iloc[:, [0]]
    predictions = model.predict(future)
    predictions = predictions[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]

    y_test = Y_test['y']
    y_pred = predictions['yhat']

    # Evaluate model performance
    mae_test = mean_absolute_error(y_test, y_pred)
    print(f"\nProphet Model Results:")
    print(f"MAE of prediction is: {mae_test:.4f}")

    Future_Dates = future_features.copy()
    Future_Dates = Future_Dates.reset_index()

    Future_Dates = Future_Dates[Future_Dates.columns[0]]
    Future_Dates = pd.DataFrame(Future_Dates)
    Future_Dates = Future_Dates.rename(columns={Future_Dates.columns[0]: 'ds'})

    Future_Prices = model.predict(Future_Dates)
    Future_Prices = Future_Prices[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]

    Future_Prices = Future_Prices.set_index('ds')

    Test_Data = pd.DataFrame(Y_test)
    Test_Data = Test_Data.reset_index()

    y_pred = pd.DataFrame(y_pred)
    Test_Data = pd.concat([Test_Data, y_pred], axis=1)
    Test_Data = Test_Data.set_index('ds')
    Test_Data = Test_Data.drop(columns=['index'])


    plt.figure(figsize=(16, 8))
    plt.title(f'Prophet Forecast for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Test_Data['y'])
    plt.plot(Test_Data['yhat'])
    plt.plot(Future_Prices['yhat'])
    plt.legend([f'Test Data', 'Test Predictions', f'Forecast {Price_Column_Name}'],
               loc='lower right')
    plt.show()

    df_cv = cross_validation(model, initial='150 days', period='7 days', horizon='7 days')
    df_performance = performance_metrics(df_cv)

    return Future_Prices, df_performance

def Prophet_IMP(data, Price_Column_Name, future_features, dataset_size_days, train_test_split_ratio):

    Y = data[Price_Column_Name]
    size = dataset_size_days * 48
    Y = Y[-size:]

    Y = Y.reset_index()
    Y = Y.rename(columns={Y.columns[0]: 'ds', Y.columns[1]: 'y'})

    total_samples = len(Y)
    split_index = int(train_test_split_ratio * total_samples)

    Y_train = Y[:split_index]
    Y_test = Y[split_index:]

    # Changepoint_prior_scale, flexibility of trend changepoints
    # Seasonality_prior_scale, strenght of seasonal components
    model = Prophet(changepoint_prior_scale=0.03, seasonality_prior_scale = 44,
                    n_changepoints=50)
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)


    model.fit(Y_train)

    future = Y_test.iloc[:, [0]]
    predictions = model.predict(future)
    predictions = predictions[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]

    y_test = Y_test['y']
    y_pred = predictions['yhat']

    # Evaluate model performance
    mae_test = mean_absolute_error(y_test, y_pred)
    print(f"\nProphet Model Results:")
    print(f"MAE of prediction is: {mae_test:.4f}")

    Future_Dates = future_features.copy()
    Future_Dates = Future_Dates.reset_index()

    Future_Dates = Future_Dates[Future_Dates.columns[0]]
    Future_Dates = pd.DataFrame(Future_Dates)
    Future_Dates = Future_Dates.rename(columns={Future_Dates.columns[0]: 'ds'})

    Future_Prices = model.predict(Future_Dates)
    Future_Prices = Future_Prices[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]

    Future_Prices = Future_Prices.set_index('ds')

    Test_Data = pd.DataFrame(Y_test)
    Test_Data = Test_Data.reset_index()

    y_pred = pd.DataFrame(y_pred)
    Test_Data = pd.concat([Test_Data, y_pred], axis=1)
    Test_Data = Test_Data.set_index('ds')
    Test_Data = Test_Data.drop(columns=['index'])

    plt.figure(figsize=(16, 8))
    plt.title(f'Prophet Forecast for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Test_Data['y'])
    plt.plot(Test_Data['yhat'])
    plt.plot(Future_Prices['yhat'])
    plt.legend([f'Test Data', 'Test Predictions', f'Forecast {Price_Column_Name}'],
               loc='lower right')
    plt.show()

    # Initial, number of days to train model, Period to retain model,
    # Horizon number of days to forecast in future and period should be half of horizon
    # Coverage signifes proportion of actual values that fall within prediction intervals of y_lower
    # and y_upper. Assess reliability of prediction intervals
    df_cv = cross_validation(model, initial='150 days', period='7 days', horizon='7 days')
    df_performance = performance_metrics(df_cv)

    return Future_Prices, df_performance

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

    #Future_Features_df = Future_Features(N2EX_Zema_Curve,'PRICE','2_week_lag')
    #Future_Features_df.to_csv('FutFeat.csv')
    Future_Features_df = pd.read_csv('FutFeat.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    features = ['Embedded Solar Generation', 'National Demand', 'Wind Generation',
       'Temperature', 'DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year',
       'DayofMonth', 'Week', 'Settlement Period', '2_week_lag']

    Future_Predictions_Base, Performance_Base = Prophet_Base(N2EX_Features, 'N2EX Price', Future_Features_df, 200, 0.8)
    Future_Predictions_IMP, Performance_IMP = Prophet_IMP(N2EX_Features, 'N2EX Price', Future_Features_df, 200, 0.8)
    print(Performance_Base, Performance_IMP)
    

