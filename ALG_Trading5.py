import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import warnings
from Power_Features import Create_Features, Future_Features
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from xgboost import XGBRegressor
import lightgbm as lgb
from prophet import Prophet

warnings.simplefilter("ignore")

def feature_scores(X ,y, features):
    scores = mutual_info_regression(X, y, discrete_features=features)
    scores = pd.Series(scores, name="Scores", index=X.columns)
    scores = scores.sort_values(ascending=False)
    return scores

def Mutual_Information_Score(X,Y):
    X = X.astype(int)
    X1 = X.copy()
    for colname in X1:
        X1[colname], _ = X1[colname].factorize()

    features = X1.dtypes == int()

    scores = feature_scores(X, Y, features)
    print(f"\nMutual Information Scores")
    print(scores)

    scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Score")
    plt.show()


#Random Forest Regressor Forecast Method Base
def Price_Forecast_RF_Base(Historical_Features, Price_Column_Name, future_features_data, dataset_size_days):
    # Y is price and X are features
    size = dataset_size_days * 48
    Y = Historical_Features[Price_Column_Name][-size:]
    X = Historical_Features.drop(columns={Price_Column_Name})
    X = X.iloc[-size:]

    # Randomly split features and price (random state 42 menas will get same results everytime)
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=0.2, shuffle=False)

    forest_model = RandomForestRegressor(random_state=1)
    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime':val_y.index,'Predictions':predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    MAE = mean_absolute_error(val_y, predictions)

    print(f'\nRandom Forest Predictor Results for {Price_Column_Name}:')
    print(f'Mean Absolute Error: {round(MAE, 2)}')

    Mutual_Information_Score(X, Y)

    # Future_Predictions
    forecast_rf_future = forest_model.predict(future_features_data)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    plt.figure(figsize=(16, 8))
    plt.title(f'Forecast {Price_Column_Name}s using Machine Learning')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Power Price (£/MWh)', fontsize=18)
    plt.plot(val_y)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Future_Predictions_df['Predictions'])
    plt.legend([Price_Column_Name, 'Predictions'], loc='lower right')
    plt.show()

    return Future_Predictions_df, MAE

# Random Forest Regressor Method Improved
def Price_Forecast_RF_IMP(Historical_Features, Price_Column_Name, future_features_data, features, dataset_size_days):
    # Y is price and X are features
    size = dataset_size_days*48
    Y = Historical_Features[Price_Column_Name][-size:]
    X = Historical_Features[features][-size:]

    # Randomly split features and price
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=0.2, shuffle=False)

    forest_model = RandomForestRegressor(n_estimators=200,criterion='absolute_error',random_state=0,
                                         min_samples_split = 2, min_samples_leaf = 1)
    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime': val_y.index, 'Predictions': predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    MAE = mean_absolute_error(val_y, predictions)

    print(f'\nRandom Forest Predictor Improved Results for {Price_Column_Name}:')
    print(f'Mean Absolute Error: {round(MAE, 2)}')

    # Future_Predictions
    Future_Features_df = future_features_data[features]
    forecast_rf_future = forest_model.predict(Future_Features_df)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    plt.figure(figsize=(16, 8))
    plt.title(f'Forecast {Price_Column_Name}s using Machine Learning')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Power Price (£/MWh)', fontsize=18)
    plt.plot(val_y)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Future_Predictions_df['Predictions'])
    plt.legend([Price_Column_Name, 'Predictions'], loc='lower right')
    plt.show()

    return Future_Predictions_df, MAE

# XGBoost Forecast Method Base
def Price_Forecast_XGB_Base(Historical_Features, Price_Column_Name, future_features_data, dataset_size_days):
    # Y is price and X are features
    size = dataset_size_days*48
    Y = Historical_Features[Price_Column_Name][-size:]
    X = Historical_Features.drop(columns={Price_Column_Name})[-size:]

    # Randomly split features and price
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=0.2, shuffle=False)

    forest_model = XGBRegressor(objective="reg:squarederror", n_estimators=100)
    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime': val_y.index, 'Predictions': predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    MAE = mean_absolute_error(val_y, predictions)

    print(f'\nXGBoost Predictor Results for {Price_Column_Name}:')
    print(f'Mean Absolute Error: {round(MAE, 2)}')

    Mutual_Information_Score(X, Y)

    # Future_Predictions
    forecast_rf_future = forest_model.predict(future_features_data)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    plt.figure(figsize=(16, 8))
    plt.title(f'Forecast {Price_Column_Name}s using Machine Learning')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Power Price (£/MWh)', fontsize=18)
    plt.plot(val_y)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Future_Predictions_df['Predictions'])
    plt.legend([Price_Column_Name, 'Predictions'], loc='lower right')
    plt.show()

    return Future_Predictions_df, MAE

# XGBoost Forecast Method Improved
def Price_Forecast_XGB_IMP(Historical_Features, Price_Column_Name, future_features_data, features, dataset_size_days):
    # Y is price and X are features
    size = dataset_size_days * 48
    Y = Historical_Features[Price_Column_Name][-size:]
    X = Historical_Features[features][-size:]

    # Randomly split features and price
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=0.2, shuffle=False)

    forest_model = XGBRegressor(objective="reg:squarederror", n_estimators=250)
    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime': val_y.index, 'Predictions': predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    MAE = mean_absolute_error(val_y, predictions)

    print(f'\nXGBoost Predictor Improved Results for {Price_Column_Name}:')
    print(f'Mean Absolute Error: {round(MAE, 2)}')

    # Future_Predictions
    Future_Features_df = future_features_data[features]
    forecast_rf_future = forest_model.predict(Future_Features_df)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    plt.figure(figsize=(16, 8))
    plt.title(f'Forecast {Price_Column_Name}s using Machine Learning')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Power Price (£/MWh)', fontsize=18)
    plt.plot(val_y)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Future_Predictions_df['Predictions'])
    plt.legend([Price_Column_Name, 'Predictions'], loc='lower right')
    plt.show()

    return Future_Predictions_df, MAE

# Light GBM Forecast Method Base
def Light_GBM_Base(data, Price_Column_Name, future_features, dataset_size_days, train_test_split_ratio):
    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X = data.drop(columns={Price_Column_Name})
    X = X.iloc[-size:]

    Mutual_Information_Score(X, Y)

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, Y_train = X[:split_index], Y[:split_index]
    X_test, Y_test = X[split_index:], Y[split_index:]

    # Create LightGBM datasets
    lgb_train = lgb.Dataset(X_train, Y_train)
    lgb_eval = lgb.Dataset(X_test, Y_test, reference=lgb_train)

    # Want higher num_leaves for better fitting
    # Model configuration
    params = {"boosting_type": "gbdt","objective": "regression","metric": {"l2", "l1"}}

    # Train the model
    gbm = lgb.train(params, lgb_train, num_boost_round=20, valid_sets=lgb_eval,
                    callbacks=[lgb.early_stopping(stopping_rounds=5)])

    # Predict prices
    y_pred = gbm.predict(X_test, num_iteration=gbm.best_iteration)

    # Evaluate model performance
    mae_test = mean_absolute_error(Y_test, y_pred)
    print(f"\nLight GBM Base Model:")
    print(f"MAE of prediction is: {mae_test:.4f}")

    Predictions_df = pd.DataFrame({'Predictions': y_pred}, index=Y_test.index)

    # Predict prices
    Forecast_Prices = gbm.predict(future_features, num_iteration=gbm.best_iteration)
    Forecast_df = pd.DataFrame({'DateTime': future_features.index, 'Forecast_Prices': Forecast_Prices})
    Forecast_df = Forecast_df.set_index('DateTime')

    plt.figure(figsize=(16, 8))
    plt.title(f'Light GBM Model Forecast Prices for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Y_test)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Forecast_df['Forecast_Prices'])
    plt.legend([f'Recent Actual {Price_Column_Name}', 'Testing Set', f'Forecast {Price_Column_Name}'],
               loc='lower right')
    plt.show()
    return Forecast_df, mae_test

# Light GBM Forecast Method Improved
def Light_GBM_IMP(data, Price_Column_Name, future_features, features, dataset_size_days, train_test_split_ratio, num_leaves,max_depth, learn_rate):

    features1 = features.copy()
    features1.append(Price_Column_Name)

    data  = data[features1]
    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X = data.drop(columns={Price_Column_Name})
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, Y_train = X[:split_index], Y[:split_index]
    X_test, Y_test = X[split_index:], Y[split_index:]

    # Create LightGBM datasets
    lgb_train = lgb.Dataset(X_train, Y_train)
    lgb_eval = lgb.Dataset(X_test, Y_test, reference=lgb_train)

    # Want higher num_leaves for better fitting
    # Model configuration
    params = {"boosting_type": "gbdt","objective": "regression","metric": {"l2", "l1"},
              "num_leaves": num_leaves, "learning_rate": learn_rate, "feature_fraction": 0.4,
            "verbose": 0,"max_depth": max_depth}

    # Train the model
    gbm = lgb.train(params, lgb_train, num_boost_round=20, valid_sets=lgb_eval,
                    callbacks=[lgb.early_stopping(stopping_rounds=5)])

    # Predict prices
    y_pred = gbm.predict(X_test, num_iteration=gbm.best_iteration)

    # Evaluate model performance
    mae_test = mean_absolute_error(Y_test, y_pred)
    print(f"\nLight GBM Base Model:")
    print(f"MAE of prediction is: {mae_test:.4f}")

    Predictions_df = pd.DataFrame({'Predictions': y_pred}, index=Y_test.index)

    future_features = future_features[features]

    # Predict prices
    Forecast_Prices = gbm.predict(future_features, num_iteration=gbm.best_iteration)
    Forecast_df = pd.DataFrame({'DateTime': future_features.index , 'Forecast_Prices':Forecast_Prices})
    Forecast_df = Forecast_df.set_index('DateTime')

    plt.figure(figsize=(16, 8))
    plt.title(f'Light GBM Model Forecast Prices for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Y_test)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Forecast_df['Forecast_Prices'])
    plt.legend([f'Recent Actual {Price_Column_Name}', 'Testing Set', f'Forecast {Price_Column_Name}'], loc='lower right')
    plt.show()

    return Forecast_df, mae_test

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

    return Future_Prices, mae_test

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

    return Future_Prices, mae_test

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

    Future_Features_df = Future_Features(N2EX_Zema_Curve,'PRICE','2_week_lag')
    Future_Features_df.to_csv('FutFeat.csv')
    Future_Features_df = pd.read_csv('FutFeat.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)


    features = ['Embedded Solar Generation', 'National Demand', 'Wind Generation',
       'Temperature', 'DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year',
       'DayofMonth', 'Week', 'Settlement Period', '2_week_lag']

    RF_Base_Pred, RF_Base_MAE = Price_Forecast_RF_Base(N2EX_Features, 'N2EX Price',Future_Features_df, 100)
    RF_Imp_Pred, RF_Imp_MAE = Price_Forecast_RF_IMP(N2EX_Features, 'N2EX Price', Future_Features_df, features,100)
    XGB_Base_Pred, XGB_Base_MAE = Price_Forecast_XGB_Base(N2EX_Features, 'N2EX Price', Future_Features_df,100)
    XGB_Imp_Pred, XGB_Imp_MAE = Price_Forecast_XGB_IMP(N2EX_Features,'N2EX Price', Future_Features_df, features,100)
    #L_GBM_Base_Pred, L_GBM_Base_MAE = Light_GBM_Base(N2EX_Features,'N2EX Price',Future_Features_df,500, 0.9)
    #L_GBM_Imp_Pred, L_GBM_Imp_MAE = Light_GBM_IMP(N2EX_Features, 'N2EX Price',Future_Features_df, features, 500, 0.95, 55,15,0.15)
    #Prophet_Base, Prophet_Base_MAE = Prophet_Base(N2EX_Features, 'N2EX Price', Future_Features_df, 200, 0.8)
    #Prophet_IMP, Prophet_IMP_MAE = Prophet_IMP(N2EX_Features, 'N2EX Price', Future_Features_df, 200, 0.8)












