from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Dense, LSTM, GRU, Conv1D, MaxPooling1D, Flatten, MultiHeadAttention, Input,
                                     LayerNormalization, Add, Dropout, GlobalAveragePooling1D)
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error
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

import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')
from Power_Features import Create_Features, Future_Features

import warnings
warnings.simplefilter("ignore")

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

    return train_X, val_X, train_y, val_y, scores_top_n

def Price_Forecast_CatBoost(Historical_Features, Price_Column_Name, future_features_data, top_n_features,
                            train_test_split_ratio, dataset_size_days):
    X_train, X_test, y_train, y_test, scores_top_n = X_Y_Split(Historical_Features, Price_Column_Name, top_n_features,
                                                               train_test_split_ratio, dataset_size_days)

    model = CatBoostRegressor(verbose=0)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    y_test = y_test.to_frame(name='Actual')
    y_test['Predictions'] = predictions

    # Evaluate model performance
    mae_test = mean_absolute_error(y_test['Actual'].values, y_test['Predictions'].values)

    forecast_data = model.predict(future_features_data)
    future_features_data['Predictions'] = forecast_data

    return future_features_data['Predictions'].values, mae_test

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


def Q_Learning_Algorithm_Forecast_Price(Historical_Features, Future_Features_data, Price_Column_Name, dataset_size_days):

    size = dataset_size_days * 48
    Historical_Features = Historical_Features.tail(size)

    # Separate features and target
    x = Historical_Features.drop(columns=[Price_Column_Name])
    y = Historical_Features[Price_Column_Name]

    # Normalize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(x)
    future_features_scaled = scaler.transform(Future_Features_data)

    # Q-learning parameters
    n_actions = 100  # Discretize price predictions into 100 bins
    n_states = features_scaled.shape[1]
    q_table = np.zeros((n_states, n_actions))
    alpha = 0.1      # Learning rate
    gamma = 0.9      # Discount factor
    epsilon = 0.1    # Exploration rate
    n_episodes = 500

    # Discretize historical prices
    price_bins = np.linspace(y.min(), y.max(), n_actions)

    # Training loop
    for episode in range(n_episodes):
        for i in range(len(features_scaled)):
            state = features_scaled[i]
            state_idx = np.argmax(state)  # Simplified state representation

            # Choose action
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)
            else:
                action_idx = np.argmax(q_table[state_idx])

            predicted_price = price_bins[action_idx]
            actual_price = y.iloc[i]
            reward = -abs(predicted_price - actual_price)

            next_state_idx = state_idx if i == len(features_scaled) - 1 else np.argmax(features_scaled[i + 1])
            q_table[state_idx, action_idx] += alpha * (
                reward + gamma * np.max(q_table[next_state_idx]) - q_table[state_idx, action_idx]
            )

    # Forecast future prices
    forecasted_prices = []
    for i in range(len(future_features_scaled)):
        state = future_features_scaled[i]
        state_idx = np.argmax(state)
        action_idx = np.argmax(q_table[state_idx])
        forecasted_price = price_bins[action_idx]
        forecasted_prices.append(forecasted_price)

    Future_Features_data['Predictions'] = forecasted_prices
    print(Future_Features_data['Predictions'])

    # Plot actual vs predicted prices
    plt.figure(figsize=(14, 7))
    plt.plot(y.tail(672), label='Training Prices')
    plt.plot(Future_Features_data['Predictions'], label='Predicted Power Prices')
    plt.title('Q-Learning Price Forecast')
    plt.xlabel('Time')
    plt.ylabel('Power Price')
    plt.legend()
    plt.show()

    return Future_Features_data['Predictions']

"""
Improvements:

Instead of np.argmax(state), consider using clustering (e.g., KMeans) to discretize states more meaningfully.
Alternatively, use a neural network to approximate Q-values (Deep Q-Learning).

Refine Reward Function:

Add a penalty for repeated predictions or low variance.
Consider using a reward that reflects market dynamics (e.g., volatility, trend accuracy).
Increase Exploration:

Try a decaying epsilon strategy to balance exploration and exploitation over episodes.
Check Feature Scaling:

Ensure that the scaled features retain meaningful variation. Flat features lead to flat states.
"""

def Pull_Out_Viable_Features(Features_Data,price_column_name, top_n_features):

    Features_Data['Renewable_Generation'] = Features_Data['Embedded Solar Generation'] + Features_Data['Wind Generation']
    Features_Data = Features_Data.drop(columns=['Embedded Solar Generation','Wind Generation'])

    x = Features_Data.drop(columns=[price_column_name])
    y = Features_Data[price_column_name]

    scores = Mutual_Information_Score(x, y)
    scores_top_n = np.array(scores.index[:top_n_features])

    Features_Data_IMP = Features_Data[scores_top_n]

    return Features_Data_IMP


def q_learning_intraday_strategy_current_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                           n_episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):

    His_Features = Historical_Features_df.copy()
    Fut_Features_df = Future_Features_df.copy()

    actions = [1, -1, 0]  # buy, sell, hold
    action_map = {'buy': 1, 'sell': -1, 'hold': 0}
    reverse_action_map = {1: 'buy', -1: 'sell', 0: 'hold'}
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features.copy(),'IMB Price', 15)
    y = His_Features[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    # Discretize states
    states = np.argmax(x_scaled, axis=1)
    future_states = np.argmax(future_scaled, axis=1)
    n_states = x_scaled.shape[1]

    # Initialize Q-table
    q_table = np.zeros((n_states, n_actions))

    def get_reward(action, current_price, position, avg_price):
        if action == 1:
            if position >= MAX_POSITION:
                # Cannot buy more, treat as hold
                return 0, position, avg_price
            new_position = position + 1
            new_avg_price = (avg_price * position + current_price) / new_position
            return 0, new_position, new_avg_price

        elif action == -1:
            if position > 0:
                # Sell full position if at max
                profit = (current_price - avg_price) * position
                return profit, 0, 0  # Reset position and avg_price
            else:
                return 0, position, avg_price

        else:
            return 0, position, avg_price

    # Track row-wise profit (final episode only)
    row_profits = np.zeros(len(states) - 1)
    position = 0
    avg_price = 0
    positions_hist = []
    avg_prices_hist = []

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        for t in range(len(states) - 1):
            state = states[t]
            next_state = states[t + 1]
            current_price = y.iloc[t]

            # Choose action
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)
            else:
                action_idx = np.argmax(q_table[state])

            action = actions[action_idx]

            # Simulate reward
            reward, position, avg_price = get_reward(action, current_price, position, avg_price)

            # Q-learning update
            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

            # Record reward and state in final episode
            if episode == n_episodes - 1:
                row_profits[t] = reward
                positions_hist.append(position)
                avg_prices_hist.append(avg_price)

    # Cumulative profit
    historical_cumulative_profit = np.cumsum(row_profits)
    cum_prof = [0] + list(historical_cumulative_profit)
    profits_row = [0] + list(row_profits)

    Historical_Features_df_copy = His_Features.copy().iloc[:len(profits_row)]
    Historical_Features_df_copy['Profit'] = profits_row
    Historical_Features_df_copy['Cumulative_Profit'] = cum_prof
    Historical_Features_df_copy['Position'] = [0] + positions_hist
    Historical_Features_df_copy['Average_Price'] = [0] + avg_prices_hist

    # Forecast future actions
    historical_action_indices = [np.argmax(q_table[state]) for state in states]
    historical_actions = [actions[idx1] for idx1 in historical_action_indices]
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    # Forecast future prices
    forecast_prices, mae_forecast = Price_Forecast_CatBoost(His_Features.copy(), price_column,
                                                            Fut_Features_df.copy(), 22, 0.8, 200)

    Fut_Features_df[price_column] = forecast_prices

    # Forecast future actions
    predicted_action_indices = [np.argmax(q_table[state1]) for state1 in future_states]
    predicted_actions = [actions[idx] for idx in predicted_action_indices]
    Fut_Features_df['Predicted_Action'] = predicted_actions

    # Simulate future profits
    position = 0
    avg_price = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df)):
        action = Fut_Features_df['Predicted_Action'][x]
        current_price = Fut_Features_df[price_column][x]

        reward, position, avg_price = get_reward(action, current_price, position, avg_price)
        returns_forecast.append(reward)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df['Profit'] = returns_forecast
    Fut_Features_df['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df['Position'] = positions_forecast
    Fut_Features_df['Average_Price'] = avg_prices_forecast

    print(np.cumsum(returns_forecast)[-1])

    return Fut_Features_df.reset_index(), Historical_Features_df_copy.reset_index()


def q_learning_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                            n_episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features2 = Historical_Features_df.copy()
    Fut_Features_df2 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features2.copy(),'IMB Price', 15)
    y = His_Features2[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df2.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    states = np.argmax(x_scaled, axis=1)
    future_states = np.argmax(future_scaled, axis=1)
    n_states = x_scaled.shape[1]

    q_table = np.zeros((n_states, n_actions))

    def get_reward(action, current_price, position, avg_price):
        if action == 1:
            if position >= MAX_POSITION:
                # Cannot buy more, treat as hold
                return 0, position, avg_price
            new_position = position + 1
            new_avg_price = (avg_price * position + current_price) / new_position
            return 0, new_position, new_avg_price

        elif action == -1:
            if position > 0:
                # Sell full position if at max
                profit = (current_price - avg_price) * position
                return profit, 0, 0  # Reset position and avg_price
            else:
                return 0, position, avg_price

        else:
            return 0, position, avg_price

    row_profits = np.zeros(len(states) - 1)
    position = 0
    avg_price = 0
    positions_hist = []
    avg_prices_hist = []

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        for t in range(len(states) - 1):
            state = states[t]
            next_state = states[t + 1]
            current_price = y.iloc[t]

            # Decision influenced by next features
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)

            else:
                action_idx = np.argmax(q_table[next_state])

            action = actions[action_idx]

            reward, position, avg_price = get_reward(action, current_price, position, avg_price)

            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

            if episode == n_episodes - 1:
                row_profits[t] = reward
                positions_hist.append(position)
                avg_prices_hist.append(avg_price)

    cum_prof = [0] + list(np.cumsum(row_profits))
    profits_row = [0] + list(row_profits)

    Historical_Features_df_copy = His_Features2.copy().iloc[:len(profits_row)]
    Historical_Features_df_copy['Profit'] = profits_row
    Historical_Features_df_copy['Cumulative_Profit'] = cum_prof
    Historical_Features_df_copy['Position'] = [0] + positions_hist
    Historical_Features_df_copy['Average_Price'] = [0] + avg_prices_hist

    historical_actions = [actions[np.argmax(q_table[states[t + 1]])] if t + 1 < len(states) else 0 for t in range(len(states))]
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features2.copy(), price_column, Fut_Features_df2.copy(), 22, 0.8, 200)
    Fut_Features_df2[price_column] = forecast_prices

    predicted_actions = [actions[np.argmax(q_table[state])] for state in future_states]
    Fut_Features_df2['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df2)):
        action = Fut_Features_df2['Predicted_Action'][x]
        current_price = Fut_Features_df2[price_column][x]

        reward, position, avg_price = get_reward(action, current_price, position, avg_price)
        returns_forecast.append(reward)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df2['Profit'] = returns_forecast
    Fut_Features_df2['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df2['Position'] = positions_forecast
    Fut_Features_df2['Average_Price'] = avg_prices_forecast

    print(np.cumsum(returns_forecast)[-1])

    return Fut_Features_df2.reset_index(), Historical_Features_df_copy.reset_index()


def q_learning_intraday_strategy_next_price(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                                   n_episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):

    His_Features3 = Historical_Features_df.copy()
    Fut_Features_df3 = Future_Features_df.copy()

    actions = [1, -1, 0]  # buy, sell, hold
    n_actions = len(actions)

    x = His_Features3.drop(columns=[price_column])
    y = His_Features3[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    states = np.argmax(x_scaled, axis=1)
    n_states = x_scaled.shape[1]

    q_table = np.zeros((n_states, n_actions))

    def get_reward(action, current_price, position, avg_price):
        if action == 1:
            if position >= MAX_POSITION:
                # Cannot buy more, treat as hold
                return 0, position, avg_price
            new_position = position + 1
            new_avg_price = (avg_price * position + current_price) / new_position
            return 0, new_position, new_avg_price

        elif action == -1:
            if position > 0:
                # Sell full position if at max
                profit = (current_price - avg_price) * position
                return profit, 0, 0  # Reset position and avg_price
            else:
                return 0, position, avg_price

        else:
            return 0, position, avg_price

    row_profits = np.zeros(len(states) - 1)
    position = 0
    avg_price = 0
    positions_hist = []
    avg_prices_hist = []

    for episode in range(n_episodes):
        position = 0
        avg_price = 0

        if episode == n_episodes - 1:
            actions_list = []

        for t in range(len(states) - 1):
            state = states[t]
            next_price = y.iloc[t + 1]

            # Decision influenced by next features
            if np.random.rand() < epsilon:
                action = random.choice([-1, 0, 1])

            else:
                # Decision influenced by next price
                if next_price > y.iloc[t]:
                    action = 1  # buy
                elif next_price < y.iloc[t]:
                    action = -1  # sell
                else:
                    action = 0  # hold

            if episode == n_episodes - 1:
                actions_list.append(action)

            action_idx = actions.index(action)

            reward, position, avg_price = get_reward(action, y.iloc[t], position, avg_price)

            next_state = states[t + 1]
            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

            if episode == n_episodes - 1:
                row_profits[t] = reward
                positions_hist.append(position)
                avg_prices_hist.append(avg_price)

    cum_prof = [0] + list(np.cumsum(row_profits))
    profits_row = [0] + list(row_profits)

    Historical_Features_df_copy = His_Features3.copy()
    Historical_Features_df_copy['Profit'] = profits_row
    Historical_Features_df_copy['Cumulative_Profit'] = cum_prof
    Historical_Features_df_copy['Position'] = [0] + positions_hist
    Historical_Features_df_copy['Average_Price'] = [0] + avg_prices_hist

    Historical_Features_df_copy['Predicted_Action'] = actions_list + [0]

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features3.copy(), price_column, Fut_Features_df3.copy(), 22, 0.8, 200)
    Fut_Features_df3[price_column] = forecast_prices

    # Forecast future actions based on price movement
    predicted_actions = []
    for i in range(len(Fut_Features_df3) - 1):
        if forecast_prices[i + 1] > forecast_prices[i]:
            predicted_actions.append(1)
        elif forecast_prices[i + 1] < forecast_prices[i]:
            predicted_actions.append(-1)
        else:
            predicted_actions.append(0)

    predicted_actions.append(0)  # last row has no next price
    Fut_Features_df3['Predicted_Action'] = predicted_actions

    # Simulate future profits
    position = 0
    avg_price = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df3)):
        action = Fut_Features_df3['Predicted_Action'][x]
        current_price = Fut_Features_df3[price_column][x]

        reward, position, avg_price = get_reward(action, current_price, position, avg_price)
        returns_forecast.append(reward)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df3['Profit'] = returns_forecast
    Fut_Features_df3['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df3['Position'] = positions_forecast
    Fut_Features_df3['Average_Price'] = avg_prices_forecast

    return Fut_Features_df3.reset_index(), Historical_Features_df_copy.reset_index()

def sarsa_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                            n_episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features4 = Historical_Features_df.copy()
    Fut_Features_df4 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features4.copy(), 'IMB Price', 15)
    y = His_Features4[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df4.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    # Discretize states using argmax of scaled features
    states = np.argmax(x_scaled, axis=1)
    predicted_next_states = np.argmax(np.roll(x_scaled, -1, axis=0), axis=1)
    n_states = x_scaled.shape[1]

    # Initialize Q-table
    q_table = np.zeros((n_states, n_actions))

    def get_reward(action, current_price, position, avg_price):
        if action == 1:
            if position >= MAX_POSITION:
                # Cannot buy more, treat as hold
                return 0, position, avg_price
            new_position = position + 1
            new_avg_price = (avg_price * position + current_price) / new_position
            return 0, new_position, new_avg_price

        elif action == -1:
            if position > 0:
                # Sell full position if at max
                profit = (current_price - avg_price) * position
                return profit, 0, 0  # Reset position and avg_price
            else:
                return 0, position, avg_price

        else:
            return 0, position, avg_price

    row_profits = np.zeros(len(states) - 1)
    position = 0
    avg_price = 0
    positions_hist = []
    avg_prices_hist = []

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        for t in range(len(states) - 1):
            state = states[t]
            predicted_next_state = predicted_next_states[t]
            current_price = y.iloc[t]

            # Choose current action
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)
            else:
                action_idx = np.argmax(q_table[state])

            # Choose next action (on-policy)
            if np.random.rand() < epsilon:
                next_action = np.random.randint(n_actions)
            else:
                next_action = np.argmax(q_table[predicted_next_state])

            action = actions[action_idx]

            reward, position, avg_price = get_reward(action, state, predicted_next_state, avg_price)

            if episode == n_episodes - 1:
                row_profits[t] = reward
                positions_hist.append(position)
                avg_prices_hist.append(avg_price)

            # SARSA update
            q_table[state, action] += alpha * (
                    reward + gamma * q_table[predicted_next_state, next_action] - q_table[state, action]
            )

    cum_prof = [0] + list(np.cumsum(row_profits))
    profits_row = [0] + list(row_profits)

    Historical_Features_df_copy = His_Features4.copy().iloc[:len(profits_row)]
    Historical_Features_df_copy['Profit'] = profits_row
    Historical_Features_df_copy['Cumulative_Profit'] = cum_prof
    Historical_Features_df_copy['Position'] = [0] + positions_hist
    Historical_Features_df_copy['Average_Price'] = [0] + avg_prices_hist

    historical_actions = [actions[np.argmax(q_table[states[t + 1]])] if t + 1 < len(states) else 0 for t in
                          range(len(states))]
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features4.copy(), price_column, Fut_Features_df4.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df4[price_column] = forecast_prices

    # Forecast future actions
    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(q_table[state])] for state in future_states]
    Fut_Features_df4['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df4)):
        action = Fut_Features_df4['Predicted_Action'][x]
        current_price = Fut_Features_df4[price_column][x]

        reward, position, avg_price = get_reward(action, current_price, position, avg_price)
        returns_forecast.append(reward)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df4['Profit'] = returns_forecast
    Fut_Features_df4['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df4['Position'] = positions_forecast
    Fut_Features_df4['Average_Price'] = avg_prices_forecast

    return Fut_Features_df4.reset_index(), Historical_Features_df_copy.reset_index()

# Define the DQN model
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

# Experience replay buffer
class ReplayBuffer:
    def __init__(self, capacity=100):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state):
        self.buffer.append((state, action, reward, next_state))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state = zip(*batch)
        return state, action, reward, next_state

    def __len__(self):
        return len(self.buffer)

def dqn_intraday_strategy(N2EX_Features, Future_Features_df, price_column,
                          n_episodes=10, gamma=0.9, epsilon=0.1, batch_size=16, lr=0.001):

    actions = ['buy', 'sell', 'hold']
    n_actions = len(actions)

    # Separate features and target
    x = N2EX_Features.drop(columns=[price_column])
    y = N2EX_Features[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    future_scaled = scaler.transform(Future_Features_df)

    input_dim = x_scaled.shape[1]

    # Initialize networks and optimizer
    policy_net = DQN(input_dim, n_actions)
    target_net = DQN(input_dim, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    criterion = nn.MSELoss()
    replay_buffer = ReplayBuffer()

    row_profits = np.zeros(len(x_scaled) - 1)

    def get_reward(action, current_state, next_state):
        if np.argmax(next_state) > np.argmax(current_state):
            return 1 if action == 0 else -1
        elif np.argmax(next_state) < np.argmax(current_state):
            return -1 if action == 0 else 1
        else:
            return 0

    # Training loop
    for episode in range(n_episodes):
        for t in range(len(x_scaled) - 1):
            state = torch.FloatTensor(x_scaled[t])
            next_state = torch.FloatTensor(x_scaled[t + 1])
            current_price = y.iloc[t]

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    action = policy_net(state).argmax().item()

            reward = get_reward(action, x_scaled[t], x_scaled[t + 1])
            replay_buffer.push(state, action, reward, next_state)

            if episode == n_episodes - 1:
                row_profits[t] = reward * current_price

            # Sample from replay buffer
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states = replay_buffer.sample(batch_size)

                states = torch.stack(states)
                actions = torch.LongTensor(actions).unsqueeze(1)
                rewards = torch.FloatTensor(rewards).unsqueeze(1)
                next_states = torch.stack(next_states)

                q_values = policy_net(states).gather(1, actions)
                next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
                expected_q_values = rewards + gamma * next_q_values

                loss = criterion(q_values, expected_q_values)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Update target network
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())

    # Forecast future actions
    future_states = torch.FloatTensor(future_scaled)
    predicted_actions = []

    with torch.no_grad():
        for state in future_states:
            q_values = policy_net(state)
            action_index = int(torch.argmax(q_values).item())  # Ensure it's an int
            predicted_actions.append(actions[action_index])  # Map to 'buy', 'sell', 'hold'

    Future_Features_df['Predicted_Action'] = predicted_actions

    # Cumulative profit
    cumulative_profit = np.cumsum(row_profits)
    total_profit = cumulative_profit[-1] if len(cumulative_profit) > 0 else 0

    # Add to N2EX_Features
    N2EX_Features = N2EX_Features.iloc[:-1].copy()
    N2EX_Features['Profit'] = row_profits
    N2EX_Features['Cumulative_Profit'] = cumulative_profit

    print(f"Total Profit: {total_profit}")

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(cumulative_profit, label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(Future_Features_df['Predicted_Action'])

    return Future_Features_df, N2EX_Features, policy_net.state_dict()

def dqn_intraday_strategy_faster(N2EX_Features, Future_Features_df, price_column,
                          n_episodes=10, gamma=0.9, epsilon=0.1, batch_size=16, lr=0.001):

    actions = ['buy', 'sell', 'hold']
    n_actions = len(actions)

    # Separate features and target
    x = N2EX_Features.drop(columns=[price_column])
    y = N2EX_Features[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    future_scaled = scaler.transform(Future_Features_df)

    input_dim = x_scaled.shape[1]

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize networks and optimizer
    policy_net = DQN(input_dim, n_actions).to(device)
    target_net = DQN(input_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    criterion = nn.MSELoss()
    replay_buffer = ReplayBuffer()

    row_profits = np.zeros(len(x_scaled) - 1)

    def get_reward(action, current_state, next_state):
        cp = np.argmax(current_state)
        np_ = np.argmax(next_state)
        if np_ > cp:
            return 1 if action == 0 else -1
        elif np_ < cp:
            return -1 if action == 0 else 1
        else:
            return 0

    # Training loop
    for episode in range(n_episodes):
        for t in range(len(x_scaled) - 1):
            state_np = x_scaled[t]
            next_state_np = x_scaled[t + 1]
            current_price = y.iloc[t]

            state = torch.FloatTensor(state_np).to(device)
            next_state = torch.FloatTensor(next_state_np).to(device)

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    action = policy_net(state).argmax().item()

            reward = get_reward(action, state_np, next_state_np)
            replay_buffer.push(state_np, action, reward, next_state_np)

            if episode == n_episodes - 1:
                row_profits[t] = reward * current_price

            # Train every few steps
            if len(replay_buffer) >= batch_size and t % 5 == 0:
                states, actions, rewards, next_states = replay_buffer.sample(batch_size)

                states = torch.FloatTensor(states).to(device)
                actions = torch.LongTensor(actions).unsqueeze(1).to(device)
                rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                next_states = torch.FloatTensor(next_states).to(device)

                q_values = policy_net(states).gather(1, actions)
                next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
                expected_q_values = rewards + gamma * next_q_values

                loss = criterion(q_values, expected_q_values)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Update target network
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())

    # Forecast future actions
    future_states = torch.FloatTensor(future_scaled).to(device)
    predicted_actions = []

    with torch.no_grad():
        for state in future_states:
            q_values = policy_net(state)
            action_index = int(torch.argmax(q_values).item())
            predicted_actions.append(actions[action_index])

    Future_Features_df['Predicted_Action'] = predicted_actions

    # Cumulative profit
    cumulative_profit = np.cumsum(row_profits)
    total_profit = cumulative_profit[-1] if len(cumulative_profit) > 0 else 0

    # Add to N2EX_Features
    N2EX_Features = N2EX_Features.iloc[:-1].copy()
    N2EX_Features['Profit'] = row_profits
    N2EX_Features['Cumulative_Profit'] = cumulative_profit

    print(f"Total Profit: {total_profit}")

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(cumulative_profit, label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(Future_Features_df['Predicted_Action'])

    return Future_Features_df, N2EX_Features, policy_net.state_dict()

# Define Actor and Critic networks
class Actor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Actor, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Sigmoid()  # Output hedge ratio between 0 and 1
        )

    def forward(self, x):
        return self.fc(x)

class Critic(nn.Module):
    def __init__(self, input_dim):
        super(Critic, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(x)

# Function to train Actor-Critic and predict hedge ratios
def adjust_hedge_ratios(N2EX_Features_df, Future_Features_df, episodes):
    features = N2EX_Features_df.drop(columns=['N2EX Price']).values
    prices = N2EX_Features_df['N2EX Price'].values

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    future_scaled = scaler.transform(Future_Features_df.values)

    state_dim = scaled_features.shape[1]
    action_dim = 1

    actor = Actor(state_dim, action_dim)
    critic = Critic(state_dim)

    actor_optimizer = optim.Adam(actor.parameters(), lr=0.001)
    critic_optimizer = optim.Adam(critic.parameters(), lr=0.001)
    mse_loss = nn.MSELoss()

    historical_hedges = []

    for episode in range(episodes):
        for i in range(len(scaled_features) - 1):
            state = torch.FloatTensor(scaled_features[i])
            next_state = torch.FloatTensor(scaled_features[i + 1])

            action = actor(state)
            hedge_ratio = action.item()

            current_value = critic(state)
            future_value = critic(next_state).detach()
            reward = future_value - current_value


            target = reward + current_value  # TD target
            critic_loss = mse_loss(current_value, target)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            advantage = reward.detach()
            actor_loss = -advantage * torch.log(action + 1e-5)
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            if episode == episodes - 1:
                historical_hedges.append(hedge_ratio)

    # Append last hedge ratio for the final row
    last_state = torch.FloatTensor(scaled_features[-1])
    last_hedge = actor(last_state).item()
    historical_hedges.append(last_hedge)

    N2EX_Features_df['Historical_Hedge_Ratio'] = historical_hedges
    print(N2EX_Features_df['Historical_Hedge_Ratio'])

    # Calculate historical P&L
    pnl = []
    for i in range(len(prices) - 1):
        price_change = prices[i + 1] - prices[i]
        hedge_ratio = historical_hedges[i]
        pnl.append((1 - hedge_ratio) * price_change)
    pnl.append(0)  # No P&L for the last row

    N2EX_Features_df['PnL'] = pnl

    # Plot cumulative P&L
    cumulative_pnl = pd.Series(pnl).cumsum()
    plt.figure(figsize=(10, 6))
    plt.plot(cumulative_pnl, label='Cumulative P&L')
    plt.xlabel('Time Step')
    plt.ylabel('Cumulative P&L')
    plt.title('Cumulative P&L Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Predict future hedge ratios
    future_states = torch.FloatTensor(future_scaled)
    with torch.no_grad():
        predicted_hedges = actor(future_states).numpy().flatten()

    Future_Features_df['Predicted_Hedge_Ratio'] = predicted_hedges
    print(Future_Features_df['Predicted_Hedge_Ratio'])

    return N2EX_Features_df[['Historical_Hedge_Ratio', 'PnL']], Future_Features_df[['Predicted_Hedge_Ratio']]


def forecast_prices_prophet(data, forecast_days=100, plot_results=True):
    raw_data = data.copy()

    # Drop columns with 'Returns' in their name and 'Unnamed: 0' if present
    #raw_data = raw_data.loc[:, ~raw_data.columns.str.contains('Returns', case=False)]
    #raw_data = raw_data.set_index('Unnamed: 0', drop=True)

    combined_forecast = pd.DataFrame()

    for product in raw_data.columns:
        series = raw_data[product].dropna()

        # Create a DataFrame suitable for Prophet
        df = pd.DataFrame({
            'ds': series.index,
            'y': series.values
        })

        try:
            model = Prophet()
            model.fit(df)

            future = model.make_future_dataframe(periods=forecast_days)
            forecast = model.predict(future)

            # Extract the forecasted values
            forecast_series = forecast.set_index('ds')['yhat'].tail(forecast_days)
            forecast_series.name = product

            # Combine into one DataFrame
            if combined_forecast.empty:
                combined_forecast = forecast_series.to_frame()
            else:
                combined_forecast = combined_forecast.join(forecast_series, how='outer')

        except Exception as e:
            print(f"Error processing {product}: {e}")

    return combined_forecast


class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PolicyNetwork, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Softmax(dim=-1),  # Outputs sum to 1
        )

    def forward(self, x):
        return self.fc(x)

# Monte Carlo Reinforcement Learning function
def monte_carlo_hedging(raw_data, raw_data_forecast, episodes=100, gamma=0.99):
    prices = raw_data.values
    forecast = raw_data_forecast.values

    returns = np.diff(prices, axis=0)
    features = prices[:-1]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    forecast_scaled = scaler.transform(forecast)

    state_dim = scaled_features.shape[1]
    action_dim = state_dim

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=0.001)

    historical_hedges = []
    historical_pnl = []

    # Monte Carlo training loop
    for episode in range(episodes):
        log_probs = []
        rewards = []
        episode_hedges = []

        for t in range(len(scaled_features)):
            state = torch.FloatTensor(scaled_features[t])
            action = policy(state)
            hedge_ratios = action.detach().numpy()

            # Only store hedge ratios from the final episode
            if episode == episodes - 1:
                episode_hedges.append(hedge_ratios)

            if t < len(returns):
                portfolio_return = hedge_ratios * returns[t]
                reward = -np.var(portfolio_return)
                rewards.append(reward)

                log_prob = torch.sum(torch.log(torch.abs(action) + 1e-5))
                log_probs.append(log_prob)

        G = 0
        returns_episode = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns_episode.insert(0, G)

        returns_episode = torch.FloatTensor(returns_episode)
        log_probs = torch.stack(log_probs)

        returns_episode = (returns_episode - returns_episode.mean()) / (returns_episode.std() + 1e-5)
        loss = -torch.sum(log_probs * returns_episode)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Save final episode hedge ratios
        if episode == episodes - 1:
            historical_hedges = episode_hedges

    # Historical hedge ratios DataFrame
    historical_df = pd.DataFrame(historical_hedges, columns=[f'Product_{i+1}' for i in range(action_dim)])
    # Ensure you're only summing product columns
    product_columns = [col for col in historical_df.columns if col.startswith('Product_')]

    # Historical P&L
    for i in range(len(returns)):
        pnl = np.dot(historical_hedges[i], returns[i])
        historical_pnl.append(pnl)

    total_historical_pnl = np.sum(historical_pnl)

    # Predict future hedge ratios
    forecast_states = torch.FloatTensor(forecast_scaled)
    with torch.no_grad():
        predicted_hedges = []
        for state in forecast_states:
            action = policy(state)
            hedge_ratios = action.numpy()
            predicted_hedges.append(hedge_ratios)

    # Future P&L
    future_returns = np.diff(forecast, axis=0)
    future_pnl = [0]
    for i in range(len(future_returns)):
        pnl = np.dot(predicted_hedges[i], future_returns[i])
        future_pnl.append(pnl)

    total_future_pnl = np.sum(future_pnl)

    future_df = pd.DataFrame(predicted_hedges, columns=[f'Product_{i+1}' for i in range(action_dim)])

    df_plot = historical_df.copy()
    df_plot['Type'] = 'Historical'
    df_plot['P&L'] = historical_pnl

    future_df_plot = future_df.copy()
    future_df_plot['Type'] = 'Future'
    future_df_plot['P&L'] = future_pnl

    # Adjust the index of future_df_plot to continue after df_plot
    future_df_plot.index = range(len(df_plot), len(df_plot) + len(future_df_plot))

    # Append future_df_plot to df_plot
    df_plot = pd.concat([df_plot, future_df_plot])

    df_plot['Sum of Hedge Ratios'] = df_plot[df_plot.columns[:6]].sum(axis=1)
    df_plot['Cash'] = 1-df_plot['Sum of Hedge Ratios']

    # Create a mapping from 'Product_1', 'Product_2', ... to raw_data column names
    product_columns = [col for col in df_plot.columns if col.startswith("Product_")]
    new_names = {old: new for old, new in zip(product_columns, raw_data.columns)}

    # Rename columns in df_plot
    df_plot = df_plot.rename(columns=new_names)

    all_prices = pd.concat([raw_data,raw_data_forecast])

    returns_all = np.diff(all_prices, axis=0)

    # Calculate daily portfolio risk (variance of portfolio returns)
    window_size = 2  # or any number of days you want
    daily_risk = []

    portfolio_returns = [
        np.dot(df_plot.iloc[i, :7], returns_all[i])
        for i in range(len(returns_all))
    ]

    for i in range(len(portfolio_returns)):
        if i >= window_size:
            window = portfolio_returns[i - window_size:i]
            risk = np.var(window)
            daily_risk.append(risk)
        else:
            risk = np.nan  # Not enough data yet
            daily_risk.append(risk)

    # Add daily risk to df_plot
    df_plot['Risk'] = daily_risk

    # Plot Cash
    plt.figure(figsize=(12, 5))
    plt.plot(df_plot['Cash'][df_plot['Type']=='Historical'], label='Historical Cash')
    plt.plot(df_plot['Cash'][df_plot['Type']=='Future'], label='Future_Cash', color='orange')
    plt.title('Portfolio Cash Ratio Plot')
    plt.xlabel('Day')
    plt.ylabel('Cash (Ratio)')
    plt.legend()
    plt.show()

    # Plot P&L
    plt.figure(figsize=(12, 5))
    plt.plot(df_plot['P&L'][df_plot['Type']=='Historical'], label='Historical P&L')
    plt.plot(df_plot['P&L'][df_plot['Type']=='Future'], label='Future P&L', color='orange')
    plt.title('P&L Plot')
    plt.xlabel('Day')
    plt.ylabel('P&L')
    plt.legend()
    plt.show()

    # Plot P&L
    plt.figure(figsize=(12, 5))

    columns_to_plot = df_plot.columns[:-5]

    # Plot each selected column
    for col in columns_to_plot:
        plt.plot(df_plot.index, df_plot[col], label=col)

    plt.axvline(x=len(returns), color='red', linestyle='--', label='Transition Point')

    plt.title('Hedge Ratios')
    plt.xlabel('Day')
    plt.ylabel('Hedge Ratios')
    plt.legend()
    plt.show()

    # Plot Risk
    plt.figure(figsize=(12, 5))
    plt.plot(df_plot['Risk'][df_plot['Type']=='Historical'], label='Historical Daily Risk')
    plt.plot(df_plot['Risk'][df_plot['Type']=='Future'], label='Future Daily Risk', color='orange')
    plt.axvline(x=len(returns), color='red', linestyle='--', label='Transition Point')
    plt.title('Risk Plot')
    plt.xlabel('Day')
    plt.ylabel('Risk')
    plt.legend()
    plt.show()


    total_historical_risk = np.nansum(df_plot['Risk'][df_plot['Type']=='Historical'].values)
    total_future_risk =np.nansum(df_plot['Risk'][df_plot['Type']=='Future'].values)

    print(f"Total Historical P&L: {total_historical_pnl:.2f}")
    print(f"Total Future P&L: {total_future_pnl:.2f}")
    print(f"Total Historical Risk: {total_historical_risk:.2f}")
    print(f"Total Future Risk: {total_future_risk:.2f}")

    return historical_df, future_df, total_historical_pnl, total_future_pnl, total_historical_risk, total_future_risk

def Winters_Holts(prices):

    Forecast_df = pd.DataFrame()
    for col in prices.columns:

        model = ExponentialSmoothing(prices[col], trend='add', seasonal='add', seasonal_periods=5)
        fit = model.fit()
        forecast = fit.forecast(100)
        Forecast_df[col] = forecast

    Forecast_df = Forecast_df.reset_index(drop=True)

    return Forecast_df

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

    Future_Features_df = pd.read_csv('N2EX_FutFeatures.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    #x_train, x_test, y_train, y_test = X_Y_Split(N2EX_Features,'N2EX Price',21,0.9,220)

    #x_train_scaled, x_test_scaled, y_train_scaled, y_test_scaled, scaler_x, scaler_y = X_Y_Split_Scaled(N2EX_Features,'N2EX Price',21,0.9,220)

    #Future_Features_df = Future_Features_df[x_train.columns]
    """
    Q_Learning_Algorithm_Forecast_Price(N2EX_Features,Future_Features_df,"N2EX Price",200)

    Future_Features_Q_Table_Next_Features, Historical_Features_Q_Table_Next_Features = q_learning_intraday_strategy_current_state(IMB_Features,
                                                                                     Future_Features_df_IMB,
                                                                                     'IMB Price', 50, n_episodes=100,
                                                                                     alpha=0.1,
                                                                                     gamma=0.9, epsilon=0.1)


    Future_Features_Q_Table_Features, Historical_Features_Q_Table_Features = q_learning_intraday_strategy_next_state(IMB_Features,
                                                                                          Future_Features_df_IMB,
                                                                                          'IMB Price', 50, n_episodes=100,
                                                                                          alpha=0.1,
                                                                                          gamma=0.9, epsilon=0.1)

    Future_Features_Q_Table_Prices, Historical_Features_Q_Table_Prices = q_learning_intraday_strategy_next_price(IMB_Features,
                                                                                          Future_Features_df_IMB,
                                                                                          'IMB Price', 50, n_episodes=100,
                                                                                          alpha=0.1,
                                                                                          gamma=0.9, epsilon=0.1)
    

    sarsa_intraday_strategy(N2EX_Features, Future_Features_df, 'N2EX Price', n_episodes=100, alpha=0.1, gamma=0.9, epsilon=0.1)
    """
    #dqn_intraday_strategy(N2EX_Features, Future_Features_df, 'N2EX Price', n_episodes=10, gamma=0.9, epsilon=0.1)
    dqn_intraday_strategy_faster(N2EX_Features, Future_Features_df, 'N2EX Price', n_episodes=10, gamma=0.9, epsilon=0.1)

    #adjust_hedge_ratios(N2EX_Features, Future_Features_df, 10)

    #Raw_data = pd.read_csv('Raw_Data.csv')

    #Raw_data = Raw_data.loc[:, ~Raw_data.columns.str.contains('Returns', case=False)]
    #Raw_data = Raw_data.set_index('Unnamed: 0', drop=True)

    #Raw_Data_Forecast = forecast_prices_prophet(Raw_data,100,True)
    #Raw_Data_Forecast.to_csv('Raw_Data_Forecast.csv')
    #print(Raw_Data_Forecast)

    #Raw_Data_Forecast = pd.read_csv('Raw_Data_Forecast.csv')
    #Raw_Data_Forecast = Raw_Data_Forecast.set_index('ds',drop=True)

    #monte_carlo_hedging(Raw_data,Raw_Data_Forecast,100,0.99)

    #Raw_Data_Forecast = Winters_Holts(Raw_data)

    #monte_carlo_hedging(Raw_data, Raw_Data_Forecast, 100, 0.99)

