
import pandas as pd
import math
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM, GRU
import matplotlib.pyplot as plt
import json, requests, subprocess
import urllib3
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from datetime import datetime
from Power_Features import Create_Features, Future_Features
from Machine_Learning_Plus import Mutual_Information_Score, feature_scores, Feature_Dependency, Model_Weights
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint
from skopt import BayesSearchCV
from hyperopt import fmin, tpe, hp, Trials
from sklearn.model_selection import cross_val_score
from scikeras.wrappers import KerasRegressor
from skopt.space import Real, Integer, Categorical
from hyperopt.pyll.base import scope
from sklearn.model_selection import cross_val_score

import warnings
warnings.simplefilter("ignore")


def Data_Split_X_Y(data,price_column, test_train_prop, train_data_prop):

    data_len = int(train_data_prop * len(data))
    data = data[-data_len:]

    x = data.drop(columns=[price_column])
    y = data[price_column]

    training_data_len = int(len(y) * test_train_prop)

    return x, y, training_data_len

def Features_Identifier(x,y,print_yes_no):

    assert print_yes_no in ["yes", "no"], "Variable must be 'yes' or 'no'"

    if print_yes_no == "yes":

        print("Feature Scores (Mutual Info Regression) ")
        print(feature_scores(x,y,False))

        scores = Mutual_Information_Score(x, y)
        scores = pd.DataFrame(scores)
        print(f"\nMutual Information Scores")
        print(scores)

    else:

        scores = Mutual_Information_Score(x, y)
        scores = pd.DataFrame(scores)

    return scores

def create_model(optimizer='adam'):
    model = Sequential()
    # Build LSTM Model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error', optimizer=optimizer)
    return model

def Randomized_Search_CV(x_train, y_train, batch_size, epochs, optimizer):

    model = KerasRegressor(build_fn=create_model, verbose=0)

    param_dist = {
        'batch_size': batch_size,
        'epochs': epochs,
        'optimizer': optimizer
    }

    random_search = RandomizedSearchCV(estimator=model, param_distributions=param_dist, n_iter=10, cv=3,
                                       random_state=42)
    random_search.fit(x_train, y_train)

    print("RandomizedSearchCV Hyperparameter Identification")
    print("Best Parameters:", random_search.best_params_)
    print("Best Score:", random_search.best_score_)

def Grid_Search_CV(x_train, y_train, batch_size, epochs, optimizer):

    model = KerasRegressor(model=create_model, verbose=0)

    param_grid = {
        'batch_size': batch_size,
        'epochs': epochs,
        'model__optimizer': optimizer
    }

    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, scoring='neg_mean_squared_error')
    grid_search.fit(x_train, y_train)

    print("GridSearchCV Hyperparemeter Identification")
    print("Best Parameters:", grid_search.best_params_)
    print("Best Score:", grid_search.best_score_)

def Bayes_Search_CV(x_train, y_train, batch_size, epochs, optimizer):

    # Define the model
    model = KerasRegressor(model=create_model, verbose=0)

    param_grid = {
        'batch_size': batch_size,
        'epochs': epochs,
        'model__optimizer': optimizer
    }

    search_spaces = {
                                'batch_size': Categorical(batch_size),
                                'epochs': Integer(min(epochs), max(epochs)),
                                'model__optimizer': Categorical(optimizer)
                        }

    # Set up the BayesSearchCV
    bayes_search = BayesSearchCV(estimator=model, search_spaces=search_spaces, n_iter=32, cv=5,
                                 scoring='neg_mean_squared_error', random_state=42)

    # Fit the model
    bayes_search.fit(x_train, y_train)

    # Best parameters and score
    print("Best Parameters:", bayes_search.best_params_)
    print("Best Score:", bayes_search.best_score_)

# Define the objective function
def objective(params):
    model = KerasRegressor(model=create_model, optimizer=params['optimizer'], verbose=0,
                           batch_size=int(params['batch_size']), epochs=int(params['epochs']))
    score = cross_val_score(model, x_train, y_train, cv=5, scoring='neg_mean_squared_error').mean()
    return -score

def Cross_Val_Score_Opt(batch_size1, epochs1, optimizer1):

    # Define the hyperparameter space
    space = {
        'batch_size': hp.choice('batch_size', batch_size1),
        'epochs': hp.choice('epochs', epochs1),
        'optimizer': hp.choice('optimizer', optimizer1)
    }

    # Run the optimization
    trials = Trials()
    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=5, trials=trials)

    print("Cross Val Score Hyperparameter")
    print("Best Parameters: Batch Size", batch_size1[best['batch_size']], " epochs: ", epochs1[best['epochs']],
            " optimizer: ", optimizer1[best['optimizer']])

def Sequential_Model(x,y, scores, top_n_features, training_data_len, plot_title, optimal_parameters_yes_no):

    scores_top_n = scores.index[:top_n_features]
    scores_top_n = np.array(scores_top_n)

    x = x[scores_top_n]

    features_data = x.values
    prices_data = y.values
    prices_data = np.reshape(prices_data, (-1,1))

    # Scale the data
    #scaler = MinMaxScaler(feature_range=(0, 1))
    scaler = StandardScaler()
    scaled_data_x = scaler.fit_transform(features_data)
    scaled_data_y = scaler.fit_transform(prices_data)

    # Create scaled training data set
    global x_train, y_train
    x_train = scaled_data_x[0:int(training_data_len), :]
    y_train = scaled_data_y[0:int(training_data_len), :]
    x_test = scaled_data_x[int(training_data_len):, :]

    assert optimal_parameters_yes_no in ["yes", "no"], "Variable must be 'yes' or 'no'"

    if optimal_parameters_yes_no == "yes":

        Randomized_Search_CV(x_train, y_train,[1, 5, 10, 20], [1, 5, 10, 20], ['adam', 'rmsprop'])
        #Grid_Search_CV(x_train, y_train, [1, 5, 10, 20], [1, 5, 10, 20], ['adam', 'rmsprop'])
        #Bayes_Search_CV(x_train, y_train, [1, 5, 10, 20], [1, 5, 10, 20], ['adam', 'rmsprop'])
        #Cross_Val_Score_Opt([1, 5, 10, 20], [1, 5, 10, 20], ['adam', 'rmsprop'])

    else:
        pass


    # Build LSTM Model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))


    """
    model = Sequential()
    model.add(LSTM(10, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(10, return_sequences=False))
    model.add(Dense(5))
    model.add(Dense(1))
    """

    # Complile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train the model
    model.fit(x_train, y_train, batch_size=32, epochs=5)

    # Get models predicted price values
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)

    y_test_unscaled = y[training_data_len:]

    # Get root mean squared error
    rmse = np.sqrt(np.mean(predictions.reshape(-1) - y_test_unscaled.values.reshape(-1)) ** 2)
    print(f"\nModel RMSE: {round(rmse, 2)}")

    # Plot the data
    train = pd.DataFrame(y[:training_data_len])
    valid = pd.DataFrame(y[training_data_len:])
    valid['Predictions'] = predictions.flatten()

    plt.figure(figsize=(16, 8))
    plt.title(plot_title)
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Price (£/MWh)', fontsize=18)
    plt.plot(train[train.columns[0]])
    plt.plot(valid[[valid.columns[0], 'Predictions']])
    plt.legend(['Train', 'Actual', 'Predictions'], loc='lower right')
    plt.show()

    return model, scaler

def Sequential_Forecast(historical_data, scaler, price_column, future_data, model,plot_title):

    forecast = model.predict(future_data)
    forecast = scaler.inverse_transform(forecast.reshape(-1, 1)).flatten()

    future_data['Forecast'] = forecast

    plt.figure(figsize=(16, 8))
    plt.title(plot_title)
    plt.xlabel('Date', fontsize=18)
    plt.ylabel('Price (£/MWh)', fontsize=18)
    plt.plot(historical_data[price_column][-744:])
    plt.plot(future_data['Forecast'])
    plt.legend(['Actual', 'Forecast'], loc='lower right')
    plt.show()

    return future_data['Forecast']


if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"

    #N2EX_Features = Create_Features(N2EX_Zema_Curve, "PRICE", "N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    #print(N2EX_Features)

    #Future_Features_df = Future_Features(N2EX_Zema_Curve, 'PRICE', '2_week_lag')
    #Future_Features_df.to_csv('FutFeats.csv')
    Future_Features_df = pd.read_csv('FutFeats.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    #print(Future_Features_df)

    x,y,training_data_len = Data_Split_X_Y(N2EX_Features, 'N2EX Price',0.8, 0.10)
    scores = Features_Identifier(x,y,"no")
    model, scaler = Sequential_Model(x,y,scores,8,training_data_len,"N2EX Price Predictions (£/MWh)", "no")
    Sequential_Forecast(N2EX_Features, scaler, 'N2EX Price',Future_Features_df,model,"N2EX Price Forecast (£/MWh)")









