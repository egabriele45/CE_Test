import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from datetime import datetime
from Power_Features import Create_Features, Future_Features

from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout


def Sequential_Model_Old(data,period):

    response = data

    # Convert close prices to numpy array
    dataset = response.values
    # Get number of rows to train model on
    training_data_len = math.ceil(len(dataset) * 0.8)

    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)

    # Create scaled training data set
    train_data = scaled_data[0:training_data_len, :]

    x_train = []
    y_train = []

    for i in range(60, len(train_data)):
        x_train.append(train_data[i - 60:i, 0])
        y_train.append(train_data[i, 0])

    # Convert x_train and y_train to numpy arrays
    x_train, y_train = np.array(x_train), np.array(y_train)

    # Reshape Data
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    # Build LSTM Model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))

    # Complile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train the model
    model.fit(x_train, y_train, batch_size=1, epochs=1)

    # Creating the testing data set
    test_data = scaled_data[training_data_len - 60:, :]

    # Create data sets x_test, y_test
    x_test = []
    y_test = dataset[training_data_len:, :]

    for i in range(60, len(test_data)):
        x_test.append(test_data[i - 60:i, 0])

    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    # Get models predicted price values
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)

    # Get root mean squared error
    rmse = np.sqrt(np.mean(predictions - y_test) ** 2)
    print(f"\nModel RMSE: {round(rmse, 2)}")

    # Plot the data
    train = response[:training_data_len]
    valid = response[training_data_len:]
    valid['Predictions'] = predictions

    plt.figure(figsize=(16, 8))
    plt.title('Model')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Close Price USD ($)', fontsize=18)
    plt.plot(train['Close'])
    plt.plot(valid[['Close', 'Predictions']])
    plt.legend(['Train', 'Val', 'Predictions'], loc='lower right')
    plt.show()

    # Get the last 60 days of the scaled dataset + convert to np.array
    previous_period = data[-period:].values

    for x in range(period):

        # Scale the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(previous_period)

        X_test = []
        X_test.append(scaled_data)
        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1],1))

        pred_price = model.predict(X_test)
        pred_price = scaler.inverse_transform(pred_price)

        previous_period= np.append(previous_period, pred_price)
        previous_period = previous_period[1:]

        # Rescale the data
        previous_period = np.reshape(previous_period, (-1, 1))

    prediction_data = previous_period.flatten().tolist()

    # Add to prices
    # Define the start date
    start_date = datetime.now()

    # Create a custom business day offset that excludes US federal holidays
    us_bd = CustomBusinessDay(calendar=USFederalHolidayCalendar())

    # Generate the date range
    date_range = pd.bdate_range(start=start_date, periods=period, freq=us_bd)

    df_input = pd.DataFrame({'Predictions':prediction_data})
    df_input['Date'] = date_range
    df_input.index = pd.to_datetime(df_input['Date'])
    df_input = df_input.iloc[:,[0]]
    df_input = df_input.astype(float)

    data.index = pd.to_datetime(data.index)
    data[data.columns[0]] = data[data.columns[0]].astype(float)

    plt.figure(figsize=(16, 8))
    plt.title('Model')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Close Price USD ($)', fontsize=18)
    plt.plot(data['Close'][-100:])
    plt.plot(df_input['Predictions'])
    plt.legend(['Close', 'Predictions'], loc='lower right')
    plt.show()

    return df_input