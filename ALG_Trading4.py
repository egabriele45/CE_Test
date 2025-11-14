import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json, requests, subprocess, math, urllib3

from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from datetime import datetime, timedelta
from Power_Features import Create_Features, Future_Features

from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.feature_selection import mutual_info_regression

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
    print(f"\nMutual Information Scores")
    print(scores)

    scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Score")
    plt.show()

# Scaling the data however this is better approach as it incorporates categories
# Used by kaggle, StandardScaler scales data, OneHotEncoder converts categorical data into numbers
# make_column_selector in this case selects object columns to be made into numbers as they are categories
def Transform_Data(data,range_min, range_max):
    preprocessor = make_column_transformer(
        (StandardScaler(),
         make_column_selector(dtype_include=np.number)),
        (OneHotEncoder(sparse_output=False),
         make_column_selector(dtype_include=object)),)

    data_transf = preprocessor.fit_transform(data)

    scaled_data = ((data_transf - data_transf.min(axis=0)) /
                   (data_transf.max(axis=0) -  data_transf.min(axis=0)) *
                   (range_max - range_min) + range_min)

    return scaled_data

def Sequential_Model_Base(data, Numb_days, power_price, epoch_num):
    Time_period = Numb_days * 48

    # Imb_Features = Imb_Features[features_include]

    data = data.iloc[-Time_period:]

    X = data.drop(columns={power_price})
    Y = data[[power_price]]

    Mutual_Information_Score(X, Y)

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_transf = scaler.fit_transform(X)
    Y_transf = scaler.fit_transform(Y)

    training_data_len = math.ceil(len(X_transf) * 0.8)

    X_train = X_transf[0:training_data_len, :]
    Y_train = Y_transf[0:training_data_len, :]

    X_test = X_transf[training_data_len:, :]

    # Reshape Data
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    # Build LSTM Model
    model = Sequential()
    model.add(LSTM(100, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(LSTM(100, return_sequences=True))
    model.add(LSTM(100, return_sequences=True))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(1))

    optimizer = Adam(learning_rate=0.005)

    model.compile(optimizer=optimizer, loss='mean_squared_error')

    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.02, patience=15, min_lr=0.005)

    model.fit(X_train, Y_train, batch_size=32, epochs=epoch_num, validation_split=0.2,
              callbacks=[EarlyStopping(patience=15), reduce_lr])

    X_test = np.array(X_test)
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)

    Y_test = Y.iloc[training_data_len:]

    MAE = mean_absolute_error(Y_test, predictions)
    RMSE = root_mean_squared_error(Y_test, predictions)
    print(MAE, RMSE)

    # Plot the data
    Test_data = Y[training_data_len:]
    Test_data['Predictions'] = predictions

    plt.figure(figsize=(16, 8))
    plt.title('Model')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Close Price USD ($)', fontsize=18)
    plt.plot(Test_data['Imbalance Price'])
    plt.plot(Test_data['Predictions'])
    plt.legend(['Test', 'Predictions'], loc='lower right')
    plt.show()

def Sequential_Model_Imp(data, Numb_days, power_price, epoch_num, features):
    Time_period = Numb_days * 48

    data = data[features]

    data = data.iloc[-Time_period:]

    X = data.drop(columns={power_price})
    Y = data[[power_price]]

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_transf = scaler.fit_transform(X)
    Y_transf = scaler.fit_transform(Y)

    training_data_len = math.ceil(len(X_transf) * 0.8)

    X_train = X_transf[0:training_data_len, :]
    Y_train = Y_transf[0:training_data_len, :]

    X_test = X_transf[training_data_len:, :]

    # Reshape Data
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    # Build LSTM Model
    # Wider model mean increasing from 100 to 200, better for linear relationships
    # Deeper is adding more layers, more lines of model.add, better for non-linear

    model = Sequential()
    model.add(LSTM(100, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    layers.Dense(25)
    layers.BatchNormalization()
    model.add(LSTM(100, return_sequences=True))
    model.add(Dense(25))
    layers.Dropout(0.3)
    layers.BatchNormalization()
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(1))

    optimizer = Adam(learning_rate=0.005)

    model.compile(optimizer=optimizer, loss='mean_squared_error')

    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.02, patience=3, min_lr=0.005)

    history = model.fit(X_train, Y_train, batch_size=32, epochs=epoch_num, validation_split=0.2,
              callbacks=[EarlyStopping(min_delta=0.001,patience=3), reduce_lr])

    # Create dataframe of losses from model
    # Loss - Training loss (guide the optimization process during training)
    # Val_loss -  Validation loss (assesses the model's ability to generalize to new data)
    history_df = pd.DataFrame(history.history)
    history_df.loc[:, ['loss', 'val_loss']].plot()

    X_test = np.array(X_test)
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)

    Y_test = Y.iloc[training_data_len:]

    MAE = mean_absolute_error(Y_test, predictions)
    RMSE = root_mean_squared_error(Y_test, predictions)
    print(MAE, RMSE)

    # Plot the data
    Test_data = Y[training_data_len:]
    Test_data['Predictions'] = predictions

    plt.figure(figsize=(16, 8))
    plt.title('Model')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Close Price USD ($)', fontsize=18)
    plt.plot(Test_data['Imbalance Price'])
    plt.plot(Test_data['Predictions'])
    plt.legend(['Test', 'Predictions'], loc='lower right')
    plt.show()



if __name__ == '__main__':

    Imb_Zema_Curve = "EU.EL.ALL.ELEXON.SBP.SPOT"
    #Imb_Zema_Prices = Create_Features(Imb_Zema_Curve, "DIV_PRICE", "Imbalance Price")
    #Imb_Zema_Prices.to_csv('ImbPrices.csv')

    Imb_Features = pd.read_csv('ImbPrices.csv')
    Imb_Features = Imb_Features.set_index('Datetime')
    Imb_Features.index = pd.to_datetime(Imb_Features.index)

    Imb_Features.dropna()

    #Sequential_Model_Base(Imb_Features,250,'Imbalance Price',2)
    Sequential_Model_Imp(Imb_Features,365,'Imbalance Price',100,['Imbalance Price','DayofYear','Week','DayofMonth','Month','Temperature','2_week_lag'])


