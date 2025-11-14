import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVR, LinearSVR
from sklearn.linear_model import SGDRegressor

from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

from sklearn.pipeline import make_pipeline

import sys
sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')
from Power_Features import Create_Features, Future_Features

import warnings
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
    scores.sort_values(ascending=True)
    return scores

def SVM_Base(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X = X_input.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    # Scale features
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    # Scale y
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    # Train SVR
    svr = SVR(kernel='rbf')
    svr.fit(X_train_scaled, y_train_scaled)

    # Predict and inverse transform
    y_pred_scaled = svr.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"RMSE of prediction: {rmse:.4f}")

    Test_df = pd.DataFrame(y_test).copy()
    Test_df['Predictions'] = y_pred

    Future_data_scaled = scaler_x.transform(Future_data)

    Forecast_scaled = svr.predict(Future_data_scaled)
    Forecast = scaler_y.inverse_transform(Forecast_scaled.reshape(-1,1)).ravel()
    Future_data['Forecast'] = Forecast

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Test_df['N2EX Price'].tail(672), label='Actual Testing Prices')
    plt.plot(Test_df['Predictions'].tail(672), label='Predicted Prices')
    plt.plot(Future_data['Forecast'], label='Forecast Prices')
    plt.title('SVR Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def SVM_IMP(data, Future_data, Price_Column_Name, dataset_size_days, top_n_features, train_test_split_ratio):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X_input = X_input.iloc[-size:]

    scores = Mutual_Information_Score(X_input, Y)
    # Select the same top N features used during training
    scores_top_n = np.array(scores.index[:top_n_features])

    X = data[scores_top_n]
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    # Scale features
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    # Scale y
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    # SBR Model
    svr = SVR(kernel='rbf', C=0.5, epsilon=0.5, tol=0.5, verbose=False)

    svr.fit(X_train_scaled, y_train_scaled)

    # Predict and inverse transform
    y_pred_scaled = svr.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"RMSE of prediction: {rmse:.4f}")

    Test_df = pd.DataFrame(y_test).copy()
    Test_df['Predictions'] = y_pred

    Future_data = Future_data[scores_top_n]

    Future_data_scaled = scaler_x.transform(Future_data)

    Forecast_scaled = svr.predict(Future_data_scaled)
    Forecast = scaler_y.inverse_transform(Forecast_scaled.reshape(-1,1)).ravel()
    Future_data['Forecast'] = Forecast

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Test_df['N2EX Price'].tail(672), label='Actual Testing Prices')
    plt.plot(Test_df['Predictions'].tail(672), label='Predicted Prices')
    plt.plot(Future_data['Forecast'], label='Forecast Prices')
    plt.title('SVR Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def Linear_SVR_Base(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X = X_input.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    # Scale features
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    # Scale y
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    model = LinearSVR()

    model.fit(X_train_scaled, y_train_scaled)

    # Predict and inverse transform
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"RMSE of prediction: {rmse:.4f}")

    Test_df = pd.DataFrame(y_test).copy()
    Test_df['Predictions'] = y_pred

    Future_data_scaled = scaler_x.transform(Future_data)

    Forecast_scaled = model.predict(Future_data_scaled)
    Forecast = scaler_y.inverse_transform(Forecast_scaled.reshape(-1,1)).ravel()
    Future_data['Forecast'] = Forecast

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Test_df['N2EX Price'].tail(672), label='Actual Testing Prices')
    plt.plot(Test_df['Predictions'].tail(672), label='Predicted Prices')
    plt.plot(Future_data['Forecast'], label='Forecast Prices')
    plt.title('SVR Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def Linear_SVR_IMP(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio, top_n_features):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X_input = X_input.iloc[-size:]

    scores = Mutual_Information_Score(X_input, Y)
    # Select the same top N features used during training
    scores_top_n = np.array(scores.index[:top_n_features])

    X = data[scores_top_n]
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    # Scale features
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    # Scale y
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    model = LinearSVR(
        C=210,  # Regularization strength (try 0.01 to 100)
        #epsilon=0.5,  # Margin of tolerance (try 0.01 to 1.0)
        loss='epsilon_insensitive',  #or 'squared_epsilon_insensitive'
        max_iter=1010,  # Increase if convergence warnings appear
        tol=0.001,  # Lower = more precise, but slower
        random_state=42
    )

    model.fit(X_train_scaled, y_train_scaled)

    # Predict and inverse transform
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"RMSE of prediction: {rmse:.4f}")

    Test_df = pd.DataFrame(y_test).copy()
    Test_df['Predictions'] = y_pred

    Future_data = Future_data[scores_top_n]

    Future_data_scaled = scaler_x.transform(Future_data)

    Forecast_scaled = model.predict(Future_data_scaled)
    Forecast = scaler_y.inverse_transform(Forecast_scaled.reshape(-1, 1)).ravel()
    Future_data['Forecast'] = Forecast

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Test_df['N2EX Price'].tail(672), label='Actual Testing Prices')
    plt.plot(Test_df['Predictions'].tail(672), label='Predicted Prices')
    plt.plot(Future_data['Forecast'], label='Forecast Prices')
    plt.title('SVR Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def SGDRegressor_Base(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X = X_input.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    # Create a pipeline with scaling
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(loss='squared_error', penalty='elasticnet', random_state=42)
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    Historical_Data = pd.DataFrame(y_test)
    Historical_Data['Predictions'] = y_pred

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"SGDRegressor RMSE: {rmse:.4f}")

    Predictions = model.predict(Future_data)

    Future_data['Predictions'] = Predictions

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Historical_Data[Price_Column_Name], label='Actual Testing Prices')
    plt.plot(Historical_Data['Predictions'], label='Predicted Prices')
    plt.plot(Future_data['Predictions'], label='Forecast Prices')
    plt.title('SGDRegressor Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Historical_Data[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Historical_Data['Predictions'].reset_index()
    Forecast_Data = Future_data['Predictions'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def SGDRegressor_IMP(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio, top_n_features):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X_input = X_input.iloc[-size:]

    scores = Mutual_Information_Score(X_input, Y)
    # Select the same top N features used during training
    scores_top_n = np.array(scores.index[:top_n_features])

    X = data[scores_top_n]
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, y_train = X[:split_index], Y[:split_index]
    X_test, y_test = X[split_index:], Y[split_index:]

    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(
            loss='squared_error',
            penalty='elasticnet',
            alpha=0.00001,
            l1_ratio=0.5,
            tol=0.1,
            learning_rate='invscaling',
            eta0=0.007,
            random_state=42
        )
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    Historical_Data = pd.DataFrame(y_test)
    Historical_Data['Predictions'] = y_pred

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"SGDRegressor RMSE: {rmse:.4f}")

    Future_data = Future_data[scores_top_n]

    Predictions = model.predict(Future_data)

    Future_data['Predictions'] = Predictions

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(Historical_Data[Price_Column_Name], label='Actual Testing Prices')
    plt.plot(Historical_Data['Predictions'], label='Predicted Prices')
    plt.plot(Future_data['Predictions'], label='Forecast Prices')
    plt.title('SGDRegressor Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Historical_Data[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Historical_Data['Predictions'].reset_index()
    Forecast_Data = Future_data['Predictions'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

if __name__ == '__main__':

    # N2EX Features
    N2EX_Zema_Curve = 'EU.EL.GB.N2EX.HH.DA'
    #N2EX_Features = Create_Features(N2EX_Zema_Curve, 'PRICE', 'N2EX Price')
    #Future_Features_df_N2EX = Future_Features(N2EX_Zema_Curve, 'PRICE', '2_week_lag')

    #N2EX_Features = Create_Features(N2EX_Zema_Curve,"PRICE","N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    #Future_Features_df = Future_Features(power_prices_curve, price_type, price_rename)
    #Future_Features_df.to_csv('N2EX_Future_Features.csv')
    Future_Features_df = pd.read_csv('N2EX_Future_Features.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    #SVM_Base(N2EX_Features, Future_Features_df, 'N2EX Price',500, 0.8)

    #SVM_IMP(N2EX_Features, Future_Features_df, 'N2EX Price', 500, 11, 0.8)

    #Linear_SVR_Base(N2EX_Features, Future_Features_df, 'N2EX Price', 500, 0.8)

    #Linear_SVR_IMP(N2EX_Features, Future_Features_df, 'N2EX Price', 500, 0.90, 12)

    #SGDRegressor_Base(N2EX_Features, Future_Features_df, 'N2EX Price', 200, 0.8)

    SGDRegressor_IMP(N2EX_Features, Future_Features_df, 'N2EX Price', 200, 0.8, 12)








