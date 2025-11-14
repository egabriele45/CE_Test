
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge
import tensorflow as tf

from prophet import Prophet
from lightgbm import LGBMRegressor

import pandas as pd
import warnings
import sys
sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')

from Power_Features import Create_Features, Future_Features
import numpy as np
warnings.simplefilter('ignore')

from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from keras.models import Sequential
from keras.layers import Dense, LSTM, GRU, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.svm import SVR, LinearSVR
from sklearn.linear_model import SGDRegressor

from sklearn.pipeline import make_pipeline

from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

import matplotlib.pyplot as plt

def X_Y_Split(Historical_Features, Price_Column_Name, top_n_features, train_test_split_ratio, dataset_size_days):
    # Y is price and X are features
    size = dataset_size_days * 48
    Y = Historical_Features[Price_Column_Name][-size:]
    X_input = Historical_Features.drop(columns={Price_Column_Name})[-size:]

    scores = Mutual_Information_Score(X_input, Y)
    # Select the same top N features used during training
    scores_top_n = np.array(scores.index[:top_n_features])

    X = Historical_Features[scores_top_n]
    X = X.iloc[-size:]

    # Randomly split features and price
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=1-train_test_split_ratio, random_state=42, shuffle=False)

    return train_X, val_X, train_y, val_y, scores_top_n

def feature_scores(X, y, features):
    scores = mutual_info_regression(X, y, discrete_features=features)
    scores = pd.Series(scores, name='Scores', index=X.columns)
    scores = scores.sort_values(ascending=False)
    return scores


def Mutual_Information_Score(X, Y):
    X = X.astype(int)
    X1 = X.copy()
    for colname in X1:
        X1[colname], _ = X1[colname].factorize()

    features = X1.dtypes == int()

    scores = feature_scores(X, Y, features)
    return scores

def Prophet_BASE(data, Price_Column_Name, future_features, dataset_size_days, train_test_split_ratio):

    Y = data[Price_Column_Name]
    size = dataset_size_days * 48
    Y = Y[-size:]
    Y = pd.DataFrame(Y.reset_index())
    Y = Y.rename(columns={'Datetime': 'ds', Price_Column_Name: 'y'})
    total_samples = len(Y)
    split_index = int(train_test_split_ratio * total_samples)

    # Basic Prophet Model
    model = Prophet()

    for col in Y.columns:
        if col not in ['ds', 'y']:
            model.add_regressor(col)

    Y_train = Y[:split_index]
    Y_test = Y[split_index:]
    Training_Data = Y_train[['ds', 'y']]
    model.fit(Y_train)
    y_act = Y_test['y']
    predictions = model.predict(Y_test)
    predictions = predictions[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]
    y_pred = predictions['yhat']
    predictions = predictions.reset_index(drop=True)
    y_act = y_act.reset_index(drop=True)
    predictions = pd.concat([predictions, y_act], axis=1)
    Future_Dates = future_features.copy()
    Future_Dates = Future_Dates.reset_index()
    Future_Dates = Future_Dates.rename(columns={Future_Dates.columns[0]: 'ds'})
    Future_Prices = model.predict(Future_Dates)
    Future_Prices = Future_Prices[['ds', 'yhat_lower', 'yhat_upper', 'yhat']]

    return Training_Data, predictions, Future_Prices

def Light_GBM_IMP(data, future_features, Price_Column_Name, dataset_size_days, train_test_split_ratio, top_n_features):
    # Split the data
    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(
        data, Price_Column_Name, top_n_features, train_test_split_ratio, dataset_size_days
    )

    # Create a pipeline with preprocessing and LightGBM
    pipeline = make_pipeline(
        StandardScaler(),  # Optional: remove if not needed
        LGBMRegressor(random_state=42)
    )

    # Fit the pipeline
    pipeline.fit(X_train, y_train)

    # Predict prices
    y_pred = pipeline.predict(X_test)

    Predictions_df = pd.DataFrame({'Predictions': y_pred}, index=y_test.index)

    # Forecast future prices
    future_features = future_features[scores_top_n]
    Forecast_Prices = pipeline.predict(future_features)
    Forecast_df = pd.DataFrame({'DateTime': future_features.index, 'Forecast_Prices': Forecast_Prices})
    Forecast_df = Forecast_df.set_index('DateTime')

    # Prepare outputs
    Training_Data = y_train.reset_index()
    Testing_Data = y_test.reset_index()
    Testing_Predictions = Predictions_df.reset_index()
    Forecast_df = Forecast_df.reset_index()

    return Training_Data, Testing_Data, Testing_Predictions, Forecast_df


def SVM(data, Future_data, Price_Column_Name, dataset_size_days, top_n_features, train_test_split_ratio):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(data, Price_Column_Name, top_n_features, train_test_split_ratio, dataset_size_days)

    svr = make_pipeline(StandardScaler(),SVR(kernel='rbf'))

    svr.fit(X_train, y_train)  # Ensure y_train is 1D for SVR

    # Predict and inverse transform
    y_pred = svr.predict(X_test)

    Test_df = pd.DataFrame(y_test, columns=[Price_Column_Name])
    Test_df['Predictions'] = y_pred

    # Prepare future data
    Future_data = Future_data[scores_top_n]
    Forecast = svr.predict(Future_data)
    Future_data['Forecast'] = Forecast

    # Reset indexes for consistency
    Training_Data = pd.DataFrame(y_train, columns=[Price_Column_Name]).reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data


# Linear SVR Function
def Linear_SVR(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio, top_n_features):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(data, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Base Model
    model = make_pipeline(
        StandardScaler(),
        LinearSVR(random_state=42)
    )

    model.fit(X_train, y_train)

    # Predict and inverse transform
    y_pred = model.predict(X_test)

    Test_df = pd.DataFrame(y_test).copy()
    Test_df['Predictions'] = y_pred

    Future_data = Future_data[scores_top_n]

    Forecast = model.predict(Future_data)
    Future_data['Forecast'] = Forecast

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Test_df[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Test_df['Predictions'].reset_index()
    Forecast_Data = Future_data['Forecast'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

def SGDRegressor_Base(data, Future_data, Price_Column_Name, dataset_size_days, train_test_split_ratio, top_n_features):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(data, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Base Model
    model = make_pipeline(
        StandardScaler(),
        SGDRegressor(random_state=42)
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    Historical_Data = pd.DataFrame(y_test)
    Historical_Data['Predictions'] = y_pred

    Future_data = Future_data[scores_top_n]
    Predictions = model.predict(Future_data)
    Future_data['Predictions'] = Predictions

    Training_Data = y_train.reset_index()
    Actual_Testing_Data = Historical_Data[Price_Column_Name].reset_index()
    Predictions_Testing_Data = Historical_Data['Predictions'].reset_index()
    Forecast_Data = Future_data['Predictions'].reset_index()

    return Training_Data, Actual_Testing_Data, Predictions_Testing_Data, Forecast_Data

# Random Forest Regressor Method Improved
def Price_Forecast_RF(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                      train_test_split_ratio, dataset_size_days):

    train_X, val_X, train_y, val_y, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Base Model
    forest_model = RandomForestRegressor(random_state=42)

    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime': val_y.index, 'Predictions': predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    # Future_Predictions
    Future_Features_df = future_features_data[scores_top_n]
    forecast_rf_future = forest_model.predict(Future_Features_df)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    Training_Data = train_y.reset_index()
    Actual_Testing_Data = val_y.reset_index()
    Testing_Predictions_Data = Predictions_df['Predictions'].reset_index()
    Forecast_Data = Future_Predictions_df['Predictions'].reset_index()

    return Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_XGB(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    train_X, val_X, train_y, val_y, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                             train_test_split_ratio, dataset_size_days)

    forest_model = XGBRegressor(random_state=42)

    forest_model.fit(train_X, train_y)
    predictions = forest_model.predict(val_X)
    Predictions_df = pd.DataFrame({'DateTime': val_y.index, 'Predictions': predictions})
    Predictions_df = Predictions_df.set_index('DateTime')

    # Future_Predictions
    Future_Features_df = future_features_data[scores_top_n]
    forecast_rf_future = forest_model.predict(Future_Features_df)

    Future_Predictions_df = pd.DataFrame({'Predictions': forecast_rf_future})
    Future_Predictions_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Predictions_df = Future_Predictions_df.astype(float)

    Training_Data = train_y.reset_index()
    Actual_Testing_Data = val_y.reset_index()
    Testing_Predictions_Data = Predictions_df['Predictions'].reset_index()
    Forecast_Data = Future_Predictions_df['Predictions'].reset_index()

    return Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_CatBoost(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                             train_test_split_ratio, dataset_size_days)

    model = CatBoostRegressor(verbose=0)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    forecast_data = model.predict(future_features_data)
    future_features_data['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features_data['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_ExtraTrees(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    model = ExtraTreesRegressor()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_data = future_features_data[X_train.columns]

    forecast_data = model.predict(future_features_data)
    future_features_data['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features_data['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_BayesianRidge(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Base Model
    model = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_data = future_features_data[X_train.columns]

    forecast_data = model.predict(future_features_data)
    future_features_data['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features_data['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_LSTM(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Reshape input to be 3D [samples, timesteps, features]
    X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
    X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

    # Define LSTM model
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(1, X_train.shape[1])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(X_train_reshaped, y_train, epochs=50, verbose=0)
    predictions = model.predict(X_test_reshaped)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features = future_features[X_train.columns]

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_GRU(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Reshape input to be 3D [samples, timesteps, features]
    X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
    X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

    # Define GRU model
    model = Sequential()
    model.add(GRU(50, activation='relu', input_shape=(1, X_train.shape[1])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(X_train_reshaped, y_train, epochs=50, verbose=0)
    predictions = model.predict(X_test_reshaped)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features = future_features[X_train.columns]
    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_TCN(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    # Reshape input to be 3D [samples, timesteps, features]
    X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
    X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

    # Define TCN-like model using Conv1D
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=1, activation='relu', input_shape=(1, X_train.shape[1])))
    model.add(MaxPooling1D(pool_size=1))
    model.add(Flatten())
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(X_train_reshaped, y_train, epochs=50, verbose=0)
    predictions = model.predict(X_test_reshaped)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features = future_features[X_train.columns]

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_Transformer(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    future_features = future_features[X_train.columns]

    # Initialize scalers
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # Scale X
    X_train_scaled = X_scaler.fit_transform(X_train)
    X_test_scaled = X_scaler.transform(X_test)
    future_features_scaled = X_scaler.transform(future_features)

    # Scale y
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1))

    # Reshape input to be 3D [samples, timesteps, features]
    X_train_reshaped = np.reshape(X_train_scaled, (X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_test_reshaped = np.reshape(X_test_scaled, (X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
    future_features_reshaped = np.reshape(future_features_scaled,
                                          (future_features_scaled.shape[0], 1, future_features_scaled.shape[1]))

    # Define Transformer-like model using Functional API
    inputs = tf.keras.Input(shape=(1, X_train.shape[1]))
    attention_output = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=2)(inputs, inputs)
    flatten = tf.keras.layers.Flatten()(attention_output)
    dense = tf.keras.layers.Dense(1)(flatten)

    model = tf.keras.Model(inputs=inputs, outputs=dense)
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(X_train_reshaped, y_train_scaled, epochs=50, verbose=0)
    predictions_scaled = model.predict(X_test_reshaped)
    predictions = y_scaler.inverse_transform(predictions_scaled)

    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    forecast_scaled = model.predict(future_features_reshaped)
    forecast = y_scaler.inverse_transform(forecast_scaled)
    future_features['Predictions'] = forecast

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_Hybrid_XGBoost_LSTM(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)
    # Ensure future_features has the same columns as X_train
    future_features = future_features[X_train.columns]

    # Initialize scalers
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    lstm_input_scaler = StandardScaler()

    # Scale features and target
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1))

    # Train XGBoost model
    xgb_model = XGBRegressor(objective="reg:squarederror", n_estimators=250)
    xgb_model.fit(X_train_scaled, y_train_scaled)

    # Get XGBoost predictions
    xgb_preds_train = xgb_model.predict(X_train_scaled).reshape(-1, 1)
    xgb_preds_test = xgb_model.predict(X_test_scaled).reshape(-1, 1)

    # Combine original features with XGBoost predictions
    X_train_combined = np.concatenate([X_train_scaled, xgb_preds_train], axis=1)
    X_test_combined = np.concatenate([X_test_scaled, xgb_preds_test], axis=1)

    # Scale combined input for LSTM
    X_train_scaled_2 = lstm_input_scaler.fit_transform(X_train_combined)
    X_test_scaled_2 = lstm_input_scaler.transform(X_test_combined)

    # Reshape for LSTM: (samples, timesteps=1, features)
    X_train_scaled_2 = X_train_scaled_2.reshape((X_train_scaled_2.shape[0], 1, X_train_scaled_2.shape[1]))
    X_test_scaled_2 = X_test_scaled_2.reshape((X_test_scaled_2.shape[0], 1, X_test_scaled_2.shape[1]))

    # Define and train LSTM model
    lstm_model = Sequential()
    lstm_model.add(LSTM(50, activation='relu', input_shape=(1, X_train_scaled_2.shape[2])))
    lstm_model.add(Dense(1))
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(X_train_scaled_2, y_train_scaled, epochs=50, verbose=0)

    # Predict and inverse-transform
    predictions_scaled = lstm_model.predict(X_test_scaled_2)
    predictions = y_scaler.inverse_transform(predictions_scaled)

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    # Forecast future
    future_scaled = x_scaler.transform(future_features)
    future_preds_xgb = xgb_model.predict(future_scaled).reshape(-1, 1)
    future_combined = np.concatenate([future_scaled, future_preds_xgb], axis=1)
    future_scaled_2 = lstm_input_scaler.transform(future_combined)
    future_scaled_2 = future_scaled_2.reshape((future_scaled_2.shape[0], 1, future_scaled_2.shape[1]))
    future_preds_scaled = lstm_model.predict(future_scaled_2)
    forecast = y_scaler.inverse_transform(future_preds_scaled)
    future_features['Predictions'] = forecast

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_Hybrid_RF_GRU(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    x_train, x_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)
    # Ensure future_features has the same columns as X_train
    future_features = future_features[x_train.columns]

    # Scale features and targets
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train_scaled = x_scaler.fit_transform(x_train)
    x_test_scaled = x_scaler.transform(x_test)
    y_train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))

    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(x_train_scaled, y_train_scaled.ravel())
    rf_predictions_train = rf.predict(x_train_scaled).reshape(-1, 1)
    rf_predictions_test = rf.predict(x_test_scaled).reshape(-1, 1)

    # Combine RF predictions with original features
    x_train_combined = np.concatenate([x_train_scaled, rf_predictions_train], axis=1)
    x_test_combined = np.concatenate([x_test_scaled, rf_predictions_test], axis=1)

    # Reshape for GRU
    x_train_gru = x_train_combined.reshape((x_train_combined.shape[0], 1, x_train_combined.shape[1]))
    x_test_gru = x_test_combined.reshape((x_test_combined.shape[0], 1, x_test_combined.shape[1]))

    # Build and train GRU
    gru = Sequential()
    gru.add(GRU(units=50, input_shape=(1, x_train_combined.shape[1])))
    gru.add(Dense(1))
    gru.compile(optimizer='adam', loss='mean_squared_error')
    gru.fit(x_train_gru, y_train_scaled, epochs=50, batch_size=32, verbose=-1)

    # Predict and inverse transform
    gru_predictions_scaled = gru.predict(x_test_gru)
    predictions = y_scaler.inverse_transform(gru_predictions_scaled)

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    # Forecast future
    future_scaled = x_scaler.transform(future_features)

    future_predicted_rf = rf.predict(future_scaled).reshape(-1, 1)
    future_combined = np.concatenate([future_scaled, future_predicted_rf], axis=1)
    future_reshaped_gru = future_combined.reshape((future_combined.shape[0], 1, future_combined.shape[1]))
    gru_predictions_fut_scaled = gru.predict(future_reshaped_gru)
    future_predictions = y_scaler.inverse_transform(gru_predictions_fut_scaled)

    future_features['Predictions'] = future_predictions

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_CNN(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    x_train, x_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)
    # Ensure future_features has the same columns as X_train
    future_features = future_features[x_train.columns]

    # Scale features and targets
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train_scaled = x_scaler.fit_transform(x_train).reshape(-1, x_train.shape[1], 1)
    x_test_scaled = x_scaler.transform(x_test).reshape(-1, x_test.shape[1], 1)
    y_train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))

    # Build CNN model
    model = Sequential([
        Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(x_train.shape[1], 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(x_train_scaled, y_train_scaled, epochs=50, verbose=1)

    # Forecast
    predictions = model.predict(x_test_scaled)
    predictions = y_scaler.inverse_transform(predictions)

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    future_scaled = x_scaler.transform(future_features).reshape(-1, future_features.shape[1], 1)
    future_predictions_scaled = model.predict(future_scaled)
    future_predictions = y_scaler.inverse_transform(future_predictions_scaled)

    future_features['Predictions'] = future_predictions

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_XGB_Transformer_Hybrid(Historical_Features, Price_Column_Name, future_features, top_n_features,
                       train_test_split_ratio, dataset_size_days):

    x_train, x_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)
    # Ensure future_features has the same columns as X_train
    future_features = future_features[x_train.columns]

    # Initialize scalers
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # Scale features and target
    X_train_scaled = x_scaler.fit_transform(x_train)
    X_test_scaled = x_scaler.transform(x_test)
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1))

    # Train XGBoost model
    xgb_model = XGBRegressor(objective="reg:squarederror", n_estimators=250)
    xgb_model.fit(X_train_scaled, y_train_scaled.ravel())

    # Get XGBoost predictions (1D output)
    xgb_preds_train = xgb_model.predict(X_train_scaled).reshape(-1, 1, 1)
    xgb_preds_test = xgb_model.predict(X_test_scaled).reshape(-1, 1, 1)

    # Define Transformer-like model using Functional API
    inputs = tf.keras.Input(shape=(1, 1))
    attention_output = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=1)(inputs, inputs)
    flatten = tf.keras.layers.Flatten()(attention_output)
    dense = tf.keras.layers.Dense(1)(flatten)

    model = tf.keras.Model(inputs=inputs, outputs=dense)
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(xgb_preds_train, y_train_scaled, epochs=50, verbose=0)
    predictions_scaled = model.predict(xgb_preds_test)
    predictions = y_scaler.inverse_transform(predictions_scaled)

    future_features_scaled = x_scaler.transform(future_features)
    future_features_pred_xgb = xgb_model.predict(future_features_scaled).reshape(-1, 1, 1)
    future_features_pred_TR = model.predict(future_features_pred_xgb)
    future_predictions = y_scaler.inverse_transform(future_features_pred_TR)

    future_features['Predictions'] = future_predictions

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

if __name__ == '__main__':


    # N2EX Predictions
    N2EX_Zema_Curve = 'EU.EL.GB.N2EX.HH.DA'
    #N2EX_Features = Create_Features(N2EX_Zema_Curve, 'PRICE', 'N2EX Price')
    #Future_Features_df_N2EX = Future_Features(N2EX_Zema_Curve, 'PRICE', '2_week_lag')

    #N2EX_Features.to_csv('N2EXFeatures.csv')
    #Future_Features_df_N2EX.to_csv('FutFeats.csv')

    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    Future_Features_df = pd.read_csv('FutFeats.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)
    Future_Features_df_N2EX = Future_Features_df.copy()

    Training_N2EX_Prophet, Predictions_N2EX_Prophet, Future_Predictions_N2EX_Prophet = Prophet_BASE(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 200, 0.8)
    
    Training_N2EX_LGBM, Testing_N2EX_LGBM, Testing_Predictions_N2EX_LGBM, Forecast_N2EX_LGBM = Light_GBM_IMP(
        N2EX_Features, Future_Features_df_N2EX, 'N2EX Price',200, 0.8, 23)
    
    Training_Data_N2EX_SVM, Actual_Testing_Data_N2EX_SVM, Predictions_Testing_Data_N2EX_SVM, Forecast_Data_N2EX_SVM = SVM(
        N2EX_Features, Future_Features_df_N2EX,'N2EX Price', 200, 23, 0.8)

    Training_Data_N2EX_LSVR, Actual_Testing_Data_N2EX_LSVR, Predictions_Testing_Data_N2EX_LSVR, Forecast_Data_N2EX_LSVR = Linear_SVR(
        N2EX_Features, Future_Features_df_N2EX, 'N2EX Price', 200, 0.80, 23)

    Training_Data_N2EX_SGDR, Actual_Testing_Data_N2EX_SGDR, Predictions_Testing_Data_N2EX_SGDR, Forecast_Data_N2EX_SGRD = SGDRegressor_Base(
        N2EX_Features, Future_Features_df_N2EX, 'N2EX Price',200, 0.8, 23)

    Training_Data_N2EX_RF, Actual_Testing_Data_N2EX_RF, Predictions_Testing_Data_N2EX_RF, Forecast_Data_N2EX_RF = Price_Forecast_RF(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_XGB, Actual_Testing_Data_N2EX_XGB, Predictions_Testing_Data_N2EX_XGB, Forecast_Data_N2EX_XGB = Price_Forecast_XGB(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_CTB, Actual_Testing_Data_N2EX_CTB, Predictions_Testing_Data_N2EX_CTB, Forecast_Data_N2EX_CTB = Price_Forecast_CatBoost(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_ET, Actual_Testing_Data_N2EX_ET, Predictions_Testing_Data_N2EX_ET, Forecast_Data_N2EX_ET = Price_Forecast_ExtraTrees(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_BR, Actual_Testing_Data_N2EX_BR, Predictions_Testing_Data_N2EX_BR, Forecast_Data_N2EX_BR = Price_Forecast_BayesianRidge(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    
    Training_Data_N2EX_LSTM, Actual_Testing_Data_N2EX_LSTM, Predictions_Testing_Data_N2EX_LSTM, Forecast_Data_N2EX_LSTM = Price_Forecast_LSTM(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
    
    Training_Data_N2EX_GRU, Actual_Testing_Data_N2EX_GRU, Predictions_Testing_Data_N2EX_GRU, Forecast_Data_N2EX_GRU = Price_Forecast_GRU(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
    
    Training_Data_N2EX_TCN, Actual_Testing_Data_N2EX_TCN, Predictions_Testing_Data_N2EX_TCN, Forecast_Data_N2EX_TCN = Price_Forecast_TCN(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
    
    Training_Data_N2EX_Transformer, Actual_Testing_Data_N2EX_Transformer, Predictions_Testing_Data_N2EX_Transformer, Forecast_Data_N2EX_Transformer = Price_Forecast_Transformer(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
    
    Training_Data_N2EX_Hyb_XGB_LSTM, Actual_Testing_Data_N2EX_Hyb_XGB_LSTM, Predictions_Testing_Data_N2EX_Hyb_XGB_LSTM, Forecast_Data_N2EX_Hyb_XGB_LSTM = Price_Forecast_Hybrid_XGBoost_LSTM(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_Hyb_RF_GRU, Actual_Testing_Data_N2EX_Hyb_RF_GRU, Predictions_Testing_Data_N2EX_Hyb_RF_GRU, Forecast_Data_N2EX_Hyb_RF_GRU = Price_Forecast_Hybrid_RF_GRU(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
    
    Training_Data_N2EX_CNN, Actual_Testing_Data_N2EX_CNN, Predictions_Testing_Data_N2EX_CNN, Forecast_Data_N2EX_CNN = Price_Forecast_CNN(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)

    Training_Data_N2EX_XG_TR, Actual_Testing_Data_XG_TR, Predictions_Testing_Data_XG_TR, Forecast_Data_XG_TR = Price_Forecast_XGB_Transformer_Hybrid(
        N2EX_Features, 'N2EX Price', Future_Features_df_N2EX, 23, 0.8, 200)
