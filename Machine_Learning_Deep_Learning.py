from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Dense, LSTM, GRU, Conv1D, MaxPooling1D, Flatten, MultiHeadAttention, Input,
                                     LayerNormalization, Add, Dropout, GlobalAveragePooling1D)
import tensorflow as tf
from sklearn.metrics import mean_squared_error
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
import sys
sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')
from Power_Features import Create_Features, Future_Features

import warnings
warnings.simplefilter("ignore")

# No scaling needed
def catboost_model(X_train, y_train, X_test, y_test, future_features):

    model = CatBoostRegressor(verbose=0)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    rmse = mean_squared_error(y_test, predictions) ** 0.5
    print(f"Catboost Regressor RMSE: {rmse:.4f}")

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    forecast_data = model.predict(future_features)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

# No scaling needed
def extratrees_model(X_train, y_train, X_test, y_test, future_features):
    model = ExtraTreesRegressor()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error ExtraTrees Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    forecast_data = model.predict(future_features)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


# Scaling required
def bayesianridge_model(X_train, y_train, X_test, y_test, future_features):

    # Base Model
    model = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error BayesianRidge Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    forecast_data = model.predict(future_features)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

# Scaling required
def lstm_model(X_train, y_train, X_test, y_test, future_features):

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

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error LSTM Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

# Scaling required
def gru_model(X_train, y_train, X_test, y_test, future_features):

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

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error GRU Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

# Scaling required
def tcn_model(X_train, y_train, X_test, y_test, future_features):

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

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error TCN Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

# Scaling required
def transformer_model(X_train, y_train, X_test, y_test, future_features):
    # Reshape input to be 3D [samples, timesteps, features]
    X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
    X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

    # Define Transformer-like model using Functional API
    inputs = tf.keras.Input(shape=(1, X_train.shape[1]))
    attention_output = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=2)(
        inputs, inputs
    )
    flatten = tf.keras.layers.Flatten()(attention_output)
    dense = tf.keras.layers.Dense(1)(flatten)

    model = tf.keras.Model(inputs=inputs, outputs=dense)
    model.compile(optimizer='adam', loss='mse')

    # Train and predict
    model.fit(X_train_reshaped, y_train, epochs=50, verbose=0)
    predictions = model.predict(X_test_reshaped)

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Transformer Model: {round(RMSE, 2)}')

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    future_features_reshaped = np.reshape(future_features, (future_features.shape[0], 1, future_features.shape[1]))

    forecast_data = model.predict(future_features_reshaped)
    future_features['Predictions'] = forecast_data

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test['Actual'].reset_index()
    Testing_Predictions_Data = y_test['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)
    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


def transformer_model_scaled(X_train, y_train, X_test, y_test, future_features):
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
    future_features_reshaped = np.reshape(future_features_scaled, (future_features_scaled.shape[0], 1, future_features_scaled.shape[1]))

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

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Transformer Model: {round(RMSE, 2)}')

    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    forecast_scaled = model.predict(future_features_reshaped)
    forecast = y_scaler.inverse_transform(forecast_scaled)
    future_features['Predictions'] = forecast

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)
    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


def feature_scores(X ,y, features):
    scores = mutual_info_regression(X, y, discrete_features=features)
    scores = pd.Series(scores, name='Scores', index=X.columns)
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

    return train_X, val_X, train_y, val_y

def X_Y_Split_Scaled(Historical_Features, Price_Column_Name, top_n_features, train_test_split_ratio, dataset_size_days):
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

    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(train_X)
    X_test_scaled = scaler_x.transform(val_X)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(train_y.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(val_y.values.reshape(-1, 1))

    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, scaler_x, scaler_y

# Scaling required for LSTM part
def hybrid_xgboost_lstm_model(X_train, y_train, X_test, y_test, future_features):
    # Ensure future_features has the same columns as X_train
    future_features = future_features[X_train.columns]

    # Train XGBoost model
    xgb_model = XGBRegressor(objective="reg:squarederror", n_estimators=250)
    xgb_model.fit(X_train, y_train)

    # Get XGBoost predictions for training set and reshape for LSTM
    xgb_preds_train = xgb_model.predict(X_train).reshape(-1, 1, 1)

    # Define and train LSTM model
    lstm_model = Sequential()
    lstm_model.add(LSTM(50, activation='relu', input_shape=(1, 1)))
    lstm_model.add(Dense(1))
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(xgb_preds_train, y_train, epochs=50, verbose=0)

    # Get XGBoost predictions for test set and reshape for LSTM
    xgb_preds_test = xgb_model.predict(X_test).reshape(-1, 1, 1)

    # Predict with LSTM
    predictions = lstm_model.predict(xgb_preds_test)

    # Evaluate performance
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Hybrid XGBoost/LSTM Model: {round(RMSE, 2)}')

    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    forecast = xgb_model.predict(future_features).reshape(-1, 1, 1)
    forecast = lstm_model.predict(forecast)
    future_features['Predictions'] = forecast

    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    #print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)
    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


def hybrid_xgboost_lstm_model_scaled(X_train, y_train, X_test, y_test, future_features):
    # Ensure future_features has the same columns as X_train
    future_features = future_features[X_train.columns]

    # Initialize scalers
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    xgb_pred_scaler = StandardScaler()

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

    # Scale XGBoost predictions for LSTM
    xgb_preds_train_scaled = xgb_pred_scaler.fit_transform(xgb_preds_train).reshape(-1, 1, 1)
    xgb_preds_test_scaled = xgb_pred_scaler.transform(xgb_preds_test).reshape(-1, 1, 1)

    # Define and train LSTM model
    lstm_model = Sequential()
    lstm_model.add(LSTM(50, activation='relu', input_shape=(1, 1)))
    lstm_model.add(Dense(1))
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(xgb_preds_train_scaled, y_train_scaled, epochs=50, verbose=0)

    # Predict and inverse-transform
    predictions_scaled = lstm_model.predict(xgb_preds_test_scaled)
    predictions = y_scaler.inverse_transform(predictions_scaled)

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Hybrid XGBoost/LSTM Model Scaled: {round(RMSE, 2)}')

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = predictions

    # Forecast future
    future_scaled = x_scaler.transform(future_features)
    future_preds = xgb_model.predict(future_scaled).reshape(-1, 1)
    future_preds_scaled = xgb_pred_scaler.transform(future_preds).reshape(-1, 1, 1)
    forecast_scaled = lstm_model.predict(future_preds_scaled)
    forecast = y_scaler.inverse_transform(forecast_scaled)
    future_features['Predictions'] = forecast

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


def hybrid_xgboost_lstm_model_scaled_richer_input(X_train, y_train, X_test, y_test, future_features):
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

    # Evaluate performance
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Hybrid XGBoost/LSTM Model Scaled Richer Input: {round(RMSE, 2)}')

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


def hybrid_rf_gru_average_predictions(x_train, x_test, y_train, y_test, future_features):

    # Scale features and targets
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train_scaled = x_scaler.fit_transform(x_train)
    x_test_scaled = x_scaler.transform(x_test)
    y_train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(x_train_scaled, y_train_scaled.ravel())
    rf_predictions = rf.predict(x_test_scaled)

    # GRU
    x_train_gru = np.reshape(x_train_scaled, (x_train_scaled.shape[0], 1, x_train_scaled.shape[1]))
    x_test_gru = np.reshape(x_test_scaled, (x_test_scaled.shape[0], 1, x_test_scaled.shape[1]))

    gru = Sequential()
    gru.add(GRU(units=50, input_shape=(x_train_gru.shape[1], x_train_gru.shape[2])))
    gru.add(Dense(1))
    gru.compile(optimizer='adam', loss='mean_squared_error')
    gru.fit(x_train_gru, y_train_scaled, epochs=50, batch_size=32, verbose=-1)
    gru_predictions = gru.predict(x_test_gru)

    # Inverse transform predictions
    rf_predictions = y_scaler.inverse_transform(rf_predictions.reshape(-1, 1))
    gru_predictions = y_scaler.inverse_transform(gru_predictions)

    # Combine predictions
    combined_predictions = (rf_predictions + gru_predictions) / 2

    # Evaluate performance
    RMSE = mean_squared_error(y_test, combined_predictions) ** 0.5
    print(f'Root Mean Squared Error Hybrid Random Forest / GRU Model Average Predictions: {round(RMSE, 2)}')

    # Prepare output
    y_test_df = y_test.to_frame(name='Actual')
    y_test_df['Predictions'] = combined_predictions

    # Forecast future
    future_scaled = x_scaler.transform(future_features)

    future_predicted_rf = rf.predict(future_scaled)

    future_features_gru = np.reshape(future_scaled, (future_scaled.shape[0], 1, future_scaled.shape[1]))
    future_predicted_gru = gru.predict(future_features_gru)

    rf_fut_predictions = y_scaler.inverse_transform(future_predicted_rf.reshape(-1, 1))
    gru_fut_predictions = y_scaler.inverse_transform(future_predicted_gru)

    # Combine predictions
    combined_fut_predictions = (rf_fut_predictions + gru_fut_predictions) / 2

    future_features['Predictions'] = combined_fut_predictions

    # Format outputs
    Actual_Training_Data = y_train.reset_index()
    Actual_Testing_Data = y_test_df['Actual'].reset_index()
    Testing_Predictions_Data = y_test_df['Predictions'].reset_index()
    Forecast_Data = future_features['Predictions'].reset_index()

    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def hybrid_rf_gru_predict_stacked_model(x_train, x_test, y_train, y_test, future_features):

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

def forecast_power_prices_cnn(X_train, y_train, X_test, y_test, future_features):

    # Scale features and targets
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_train_scaled = x_scaler.fit_transform(X_train).reshape(-1, X_train.shape[1], 1)
    x_test_scaled = x_scaler.transform(X_test).reshape(-1, X_test.shape[1], 1)
    y_train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))

    # Build CNN model
    model = Sequential([
        Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(X_train.shape[1], 1)),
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

    # Evaluate performance
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error: {round(RMSE, 2)}')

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

    print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)
    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data

def Price_Forecast_XGB_Transformer_Hybrid(x_train, y_train, x_test, y_test, future_features):
    # Ensure future_features has the same columns as x_train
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

    # Evaluate
    RMSE = mean_squared_error(y_test, predictions) ** 0.5
    print(f'Root Mean Squared Error Transformer Model: {round(RMSE, 2)}')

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

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(y_train.tail(672), label='Actual Training Prices')
    plt.plot(y_test.tail(672), label='Actual Testing Prices')
    plt.plot(future_features['Predictions'], label='Testing Predictions Prices')
    plt.title('Transformer XGBoost Hybrid Power Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    print(Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data)
    return Actual_Training_Data, Actual_Testing_Data, Testing_Predictions_Data, Forecast_Data


if __name__ == '__main__':

    # N2EX Sequential Predictions
    #N2EX_Zema_Curve = 'EU.EL.GB.N2EX.HH.DA'
    #N2EX_Features = Create_Features(N2EX_Zema_Curve, 'PRICE', 'N2EX Price')
    #N2EX_Features.to_csv('N2EXFeatures.csv')

    #Future_Features_df = Future_Features(N2EX_Zema_Curve, 'PRICE', '2_week_lag')
    #Future_Features_df.to_csv('FutFeats.csv')


    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    Future_Features_df = pd.read_csv('FutFeats.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    x_train, x_test, y_train, y_test = X_Y_Split(N2EX_Features,'N2EX Price',21,0.9,220)

    #x_train_scaled, x_test_scaled, y_train_scaled, y_test_scaled, scaler_x, scaler_y = X_Y_Split_Scaled(N2EX_Features,'N2EX Price',21,0.9,220)

    Future_Features_df = Future_Features_df[x_train.columns]

    #catboost_model(x_train, y_train, x_test, y_test,Future_Features_df)
    #extratrees_model(x_train, y_train, x_test, y_test, Future_Features_df)
    #bayesianridge_model(x_train, y_train, x_test, y_test, Future_Features_df)

    #lstm_model(x_train, y_train, x_test, y_test, Future_Features_df)
    #gru_model(x_train, y_train, x_test, y_test, Future_Features_df)
    #tcn_model(x_train, y_train, x_test, y_test, Future_Features_df)
    #transformer_model_scaled(x_train, y_train, x_test, y_test, Future_Features_df)

    #hybrid_xgboost_lstm_model(x_train, y_train, x_test, y_test, Future_Features_df)
    #hybrid_xgboost_lstm_model_scaled(x_train, y_train, x_test, y_test, Future_Features_df)
    #hybrid_xgboost_lstm_model_scaled_richer_input(x_train, y_train, x_test, y_test, Future_Features_df)

    #hybrid_rf_gru_average_predictions(x_train, x_test, y_train, y_test, Future_Features_df)
    #hybrid_rf_gru_predict_stacked_model(x_train, x_test, y_train, y_test, Future_Features_df)


    #forecast_power_prices_cnn(x_train, y_train, x_test, y_test, Future_Features_df)
    Price_Forecast_XGB_Transformer_Hybrid(x_train, y_train, x_test, y_test, Future_Features_df)
