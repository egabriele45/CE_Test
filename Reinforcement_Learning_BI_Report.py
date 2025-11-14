from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression
import numpy as np
from sklearn.model_selection import train_test_split
import sys
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from torch.distributions import Categorical

import matplotlib.pyplot as plt

sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')
from Power_Features import Create_Features, Future_Features

import warnings

warnings.simplefilter('ignore')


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
    train_X, val_X, train_y, val_y = train_test_split(X, Y, test_size=1 - train_test_split_ratio, random_state=42,
                                                      shuffle=False)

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


def Pull_Out_Viable_Features(Features_Data, price_column_name, top_n_features):
    Features_Data['Renewable_Generation'] = Features_Data['Embedded Solar Generation'] + Features_Data[
        'Wind Generation']
    Features_Data = Features_Data.drop(columns=['Embedded Solar Generation', 'Wind Generation'])

    x = Features_Data.drop(columns=[price_column_name])
    y = Features_Data[price_column_name]

    scores = Mutual_Information_Score(x, y)
    scores_top_n = np.array(scores.index[:top_n_features])

    Features_Data_IMP = Features_Data[scores_top_n]

    return Features_Data_IMP


def get_reward(action, current_price, position, avg_price, holding_duration, MAX_POSITION):
    reward = 0
    profit = 0
    new_position = position
    new_avg_price = avg_price
    new_holding_duration = holding_duration
    holding_penalty_rate = -0.001  # Penalty per time step per unit held

    if action == 1:  # Buy
        if position >= MAX_POSITION:
            reward = -0.2  # Penalize overbuying
        else:
            new_position += 1
            new_avg_price = (avg_price * position + current_price) / new_position
            reward = -0.01  # Small cost for buying
            new_holding_duration = 1  # Reset holding duration
    elif action == -1:  # Sell
        if position > 0:
            profit = (current_price - avg_price) * position
            reward = profit
            if profit < 0:
                reward += profit * 0.1  # Extra penalty for selling at a loss
            new_position = 0
            new_avg_price = 0
            new_holding_duration = 0
        else:
            reward = -0.2  # Penalize invalid sell

    elif action == 0:  # Hold
        reward = -0.005  # Small penalty for holding
        new_holding_duration += 1
        reward += holding_penalty_rate * position * new_holding_duration

    return reward, profit, new_position, new_avg_price, new_holding_duration


def q_learning_intraday_strategy_current_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                               n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features = Historical_Features_df.copy()
    Fut_Features_df = Future_Features_df.copy()

    actions = [1, -1, 0]  # buy, sell, hold
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features.copy(), 'IMB Price', 15)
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

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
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
            reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position,
                                                                               avg_price, holding_duration,
                                                                               MAX_POSITION)

            # Q-learning update
            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

    # Forecast future actions
    historical_action_indices = [np.argmax(q_table[state]) for state in states]
    historical_actions = [actions[idx1] for idx1 in historical_action_indices]

    Historical_Features_df_copy = His_Features.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    # Simulate future profits
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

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
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df)):
        action = Fut_Features_df['Predicted_Action'][x]
        current_price = Fut_Features_df[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df['Profit'] = returns_forecast
    Fut_Features_df['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df['Position'] = positions_forecast
    Fut_Features_df['Average_Price'] = avg_prices_forecast

    return Fut_Features_df.reset_index(), Historical_Features_df_copy.reset_index()


def q_learning_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                            n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features2 = Historical_Features_df.copy()
    Fut_Features_df2 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features2.copy(), 'IMB Price', 15)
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

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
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

            reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position,
                                                                               avg_price, holding_duration,
                                                                               MAX_POSITION)

            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

    historical_actions = [actions[np.argmax(q_table[states[t + 1]])] if t + 1 < len(states) else 0 for t in
                          range(len(states))]

    Historical_Features_df_copy = His_Features2.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    # Simulate future profits
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features2.copy(), price_column, Fut_Features_df2.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df2[price_column] = forecast_prices

    predicted_actions = [actions[np.argmax(q_table[future_states[t + 1]])] if t + 1 < len(future_states) else 0 for t in
                         range(len(future_states))]
    Fut_Features_df2['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df2)):
        action = Fut_Features_df2['Predicted_Action'][x]
        current_price = Fut_Features_df2[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df2['Profit'] = returns_forecast
    Fut_Features_df2['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df2['Position'] = positions_forecast
    Fut_Features_df2['Average_Price'] = avg_prices_forecast

    return Fut_Features_df2.reset_index(), Historical_Features_df_copy.reset_index()


def q_learning_intraday_strategy_next_price(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                            n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features3 = Historical_Features_df.copy()
    Fut_Features_df3 = Future_Features_df.copy()

    actions = [1, -1, 0]  # buy, sell, hold
    n_actions = len(actions)

    prices = His_Features3[price_column].values

    def define_state(current_price, previous_price):
        if current_price > previous_price:
            return 0  # uptrend
        elif current_price < previous_price:
            return 1  # downtrend
        else:
            return 2  # flat

    states = [define_state(prices[i], prices[i - 1]) if i > 0 else 2 for i in range(len(prices))]
    n_states = 3  # up, down, flat

    q_table = np.zeros((n_states, n_actions))

    # Q-learning training
    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        for t in range(len(states) - 1):
            state = states[t]

            if np.random.rand() < epsilon:
                action = random.choice(actions)
            else:
                action_idx = np.argmax(q_table[state])
                action = actions[action_idx]

            action_idx = actions.index(action)
            reward, profit, position, avg_price, holding_duration = get_reward(action, prices[t], position, avg_price,
                                                                               holding_duration, MAX_POSITION)

            next_state = states[t + 1]
            best_next_action = np.max(q_table[next_state])
            q_table[state, action_idx] += alpha * (reward + gamma * best_next_action - q_table[state, action_idx])

    # Apply Q-table to historical data
    position = 0
    avg_price = 0
    holding_duration = 0
    actions_hist = []
    profits_hist = []
    positions_hist = []
    avg_prices_hist = []

    for t in range(len(states)):
        state = states[t]
        action_idx = np.argmax(q_table[state])
        action = actions[action_idx]

        reward, profit, position, avg_price, holding_duration = get_reward(action, prices[t], position, avg_price,
                                                                           holding_duration, MAX_POSITION)

        actions_hist.append(action)
        profits_hist.append(profit)
        positions_hist.append(position)
        avg_prices_hist.append(avg_price)

    Historical_Features_df_copy = His_Features3.copy()
    Historical_Features_df_copy['Predicted_Action'] = actions_hist
    Historical_Features_df_copy['Profit'] = profits_hist
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(profits_hist)
    Historical_Features_df_copy['Position'] = positions_hist
    Historical_Features_df_copy['Average_Price'] = avg_prices_hist

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features3.copy(), price_column, Fut_Features_df3.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df3[price_column] = forecast_prices
    # Apply Q-table to forecasted prices
    position = 0
    avg_price = 0
    actions_forecast = []
    profits_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for i in range(len(forecast_prices)):
        if i == 0:
            state = 2  # flat
        else:
            state = define_state(forecast_prices[i], forecast_prices[i - 1])

        action_idx = np.argmax(q_table[state])
        action = actions[action_idx]

        reward, profit, position, avg_price, holding_duration = get_reward(action, forecast_prices[i], position,
                                                                           avg_price, holding_duration, MAX_POSITION)

        actions_forecast.append(action)
        profits_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df3['Predicted_Action'] = actions_forecast
    Fut_Features_df3['Profit'] = profits_forecast
    Fut_Features_df3['Cumulative_Profit'] = np.cumsum(profits_forecast)
    Fut_Features_df3['Position'] = positions_forecast
    Fut_Features_df3['Average_Price'] = avg_prices_forecast

    return Fut_Features_df3.reset_index(), Historical_Features_df_copy.reset_index()


def sarsa_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                       n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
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

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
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

            reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position,
                                                                               avg_price, holding_duration,
                                                                               MAX_POSITION)

            # SARSA update
            q_table[state, action] += alpha * (
                        reward + gamma * q_table[predicted_next_state, next_action] - q_table[state, action])

    historical_actions = [actions[np.argmax(q_table[states[t + 1]])] if t + 1 < len(states) else 0 for t in
                          range(len(states))]

    Historical_Features_df_copy = His_Features4.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    # Simulate future profits
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features4.copy(), price_column, Fut_Features_df4.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df4[price_column] = forecast_prices

    # Forecast future actions
    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(q_table[state])] for state in future_states]
    Fut_Features_df4['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df4)):
        action = Fut_Features_df4['Predicted_Action'][x]
        current_price = Fut_Features_df4[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                           holding_duration, MAX_POSITION)
        returns_forecast.append(profit)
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


def dqn_intraday_strategy2(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                           n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1, batch_size=16, lr=0.001):
    His_Features5 = Historical_Features_df.copy()
    Fut_Features_df5 = Future_Features_df.copy()

    actions = [-1, 0, 1]
    n_actions = len(actions)

    # Separate features and target
    x = Pull_Out_Viable_Features(His_Features5.copy(), 'IMB Price', 15)
    y = His_Features5[price_column]

    # Normalize features
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df5.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    input_dim = x_scaled.shape[1]

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize networks and optimizer
    policy_net = DQN(input_dim, n_actions).to(device)
    target_net = DQN(input_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    criterion = nn.MSELoss()
    replay_buffer = ReplayBuffer()

    # Training loop
    for episode in range(n_episodes):

        position = 0
        avg_price = 0
        holding_duration = 0

        for t in range(len(x_scaled) - 1):
            state_np = x_scaled[t]
            next_state_np = x_scaled[t + 1]
            current_price = y.iloc[t]

            state = torch.FloatTensor(state_np).to(device)

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action_index = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    action_index = policy_net(state).argmax().item()

            action = actions[action_index]

            reward, profit_x, position, avg_price, holding_duration = get_reward(action, current_price, position,
                                                                                 avg_price, holding_duration,
                                                                                 MAX_POSITION)

            # Train every few steps
            if len(replay_buffer) >= batch_size and t % 5 == 0:
                states, actions1, rewards, next_states = replay_buffer.sample(batch_size)

                states = torch.FloatTensor(states).to(device)
                actions_tensor = torch.LongTensor(actions1).unsqueeze(1).to(device)
                rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                next_states = torch.FloatTensor(next_states).to(device)

                q_values = policy_net(states).gather(1, actions_tensor)
                next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
                expected_q_values = rewards + gamma * next_q_values

                loss = criterion(q_values, expected_q_values)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Update target network
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())

    Historical_Features_df_copy = His_Features5.copy()

    historical_actions = []
    row_profits = []
    positions_hist = []
    avg_prices_hist = []

    position = 0
    avg_price = 0
    holding_duration = 0

    with torch.no_grad():
        for i, x1 in enumerate(x_scaled):
            x1_tensor = torch.FloatTensor(x1).to(device)
            q_values = policy_net(x1_tensor)

            action_index = int(torch.argmax(q_values).item())
            action = actions[action_index]

            current_price = y.iloc[i]
            reward, profit_x, position, avg_price, holding_duration = get_reward(action, current_price, position,
                                                                                 avg_price, holding_duration,
                                                                                 MAX_POSITION)

            historical_actions.append(action)
            row_profits.append(profit_x)
            positions_hist.append(position)
            avg_prices_hist.append(avg_price)

    cum_prof = list(np.cumsum(row_profits))

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = row_profits
    Historical_Features_df_copy['Cumulative_Profit'] = cum_prof
    Historical_Features_df_copy['Position'] = positions_hist
    Historical_Features_df_copy['Average_Price'] = avg_prices_hist

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features5.copy(), price_column, Fut_Features_df5.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df5[price_column] = forecast_prices

    # Forecast future actions
    future_states = torch.FloatTensor(future_scaled).to(device)
    predicted_actions = []

    with torch.no_grad():
        for state in future_states:
            q_values = policy_net(state)
            action_index = int(torch.argmax(q_values).item())
            predicted_actions.append(actions[action_index])

    Fut_Features_df5['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df5)):
        action = Fut_Features_df5['Predicted_Action'][x]
        current_price = Fut_Features_df5[price_column][x]

        reward, profit_y, position, avg_price, holding_duration = get_reward(action, current_price, position, avg_price,
                                                                             holding_duration, MAX_POSITION)
        returns_forecast.append(profit_y)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df5['Profit'] = returns_forecast
    Fut_Features_df5['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df5['Position'] = positions_forecast
    Fut_Features_df5['Average_Price'] = avg_prices_forecast

    return Fut_Features_df5.reset_index(), Historical_Features_df_copy.reset_index()


def expected_sarsa_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                                n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features6 = Historical_Features_df.copy()
    Fut_Features_df6 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    x = Pull_Out_Viable_Features(His_Features6.copy(), 'IMB Price', 15)
    y = His_Features6[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df6.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    states = np.argmax(x_scaled, axis=1)
    predicted_next_states = np.argmax(np.roll(x_scaled, -1, axis=0), axis=1)
    n_states = x_scaled.shape[1]

    q_table = np.zeros((n_states, n_actions))

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
        for t in range(len(states) - 1):
            state = states[t]
            predicted_next_state = predicted_next_states[t]
            current_price = y.iloc[t]

            # ε-greedy action selection
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)
            else:
                action_idx = np.argmax(q_table[state])
            action = actions[action_idx]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            # Expected SARSA update
            next_q_values = q_table[predicted_next_state]
            policy_probs = np.ones(n_actions) * epsilon / n_actions
            best_next_action = np.argmax(next_q_values)
            policy_probs[best_next_action] += (1.0 - epsilon)
            expected_q = np.dot(policy_probs, next_q_values)

            q_table[state, action_idx] += alpha * (reward + gamma * expected_q - q_table[state, action_idx])

    historical_actions = [actions[np.argmax(q_table[states[t + 1]])] if t + 1 < len(states) else 0 for t in
                          range(len(states))]

    Historical_Features_df_copy = His_Features6.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features6.copy(), price_column, Fut_Features_df6.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df6[price_column] = forecast_prices

    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(q_table[state])] for state in future_states]
    Fut_Features_df6['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df6)):
        action = Fut_Features_df6['Predicted_Action'][x]
        current_price = Fut_Features_df6[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df6['Profit'] = returns_forecast
    Fut_Features_df6['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df6['Position'] = positions_forecast
    Fut_Features_df6['Average_Price'] = avg_prices_forecast

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df6['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df6.reset_index(), Historical_Features_df_copy.reset_index()


def double_q_learning_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column,
                                                   MAX_POSITION,
                                                   n_episodes, alpha=0.1, gamma=0.9, epsilon=0.1):
    His_Features7 = Historical_Features_df.copy()
    Fut_Features_df7 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    x = Pull_Out_Viable_Features(His_Features7.copy(), 'IMB Price', 15)
    y = His_Features7[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df7.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    states = np.argmax(x_scaled, axis=1)
    predicted_next_states = np.argmax(np.roll(x_scaled, -1, axis=0), axis=1)
    n_states = x_scaled.shape[1]

    # Initialize two Q-tables
    q_table_A = np.zeros((n_states, n_actions))
    q_table_B = np.zeros((n_states, n_actions))

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
        for t in range(len(states) - 1):
            state = states[t]
            predicted_next_state = predicted_next_states[t]
            current_price = y.iloc[t]

            # ε-greedy action selection from combined Q-tables
            combined_q = q_table_A[state] + q_table_B[state]
            if np.random.rand() < epsilon:
                action_idx = np.random.randint(n_actions)
            else:
                action_idx = np.argmax(combined_q)
            action = actions[action_idx]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            # Randomly update one of the Q-tables
            if np.random.rand() < 0.5:
                next_action = np.argmax(q_table_A[predicted_next_state])
                target = reward + gamma * q_table_B[predicted_next_state, next_action]
                q_table_A[state, action_idx] += alpha * (target - q_table_A[state, action_idx])
            else:
                next_action = np.argmax(q_table_B[predicted_next_state])
                target = reward + gamma * q_table_A[predicted_next_state, next_action]
                q_table_B[state, action_idx] += alpha * (target - q_table_B[state, action_idx])

    # Use combined Q-tables for action prediction
    historical_actions = [
        actions[np.argmax(q_table_A[states[t + 1]] + q_table_B[states[t + 1]])] if t + 1 < len(states) else 0 for t in
        range(len(states))]

    Historical_Features_df_copy = His_Features7.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features7.copy(), price_column, Fut_Features_df7.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df7[price_column] = forecast_prices
    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(q_table_A[state] + q_table_B[state])] for state in future_states]
    Fut_Features_df7['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df7)):
        action = Fut_Features_df7['Predicted_Action'][x]
        current_price = Fut_Features_df7[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df7['Profit'] = returns_forecast
    Fut_Features_df7['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df7['Position'] = positions_forecast
    Fut_Features_df7['Average_Price'] = avg_prices_forecast

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df7['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df7.reset_index(), Historical_Features_df_copy.reset_index()


def reinforce_intraday_strategy_next_state(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                           n_episodes, alpha=0.01, gamma=0.99):
    His_Features8 = Historical_Features_df.copy()
    Fut_Features_df8 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    x = Pull_Out_Viable_Features(His_Features8.copy(), 'IMB Price', 15)
    y = His_Features8[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df8.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    states = np.argmax(x_scaled, axis=1)
    n_states = x_scaled.shape[1]

    # Initialize policy parameters (softmax weights)
    policy = np.ones((n_states, n_actions)) / n_actions

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        episode_states = []
        episode_actions = []
        episode_rewards = []

        for t in range(len(states)):
            state = states[t]
            current_price = y.iloc[t]

            # Sample action from softmax policy
            probs = np.exp(policy[state]) / np.sum(np.exp(policy[state]))
            action_idx = np.random.choice(n_actions, p=probs)
            action = actions[action_idx]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            episode_states.append(state)
            episode_actions.append(action_idx)
            episode_rewards.append(reward)

        # Compute returns
        returns = np.zeros(len(episode_rewards))
        G = 0
        for t in reversed(range(len(episode_rewards))):
            G = episode_rewards[t] + gamma * G
            returns[t] = G

        # Update policy using REINFORCE
        for t in range(len(episode_states)):
            state = episode_states[t]
            action_idx = episode_actions[t]
            probs = np.exp(policy[state]) / np.sum(np.exp(policy[state]))
            grad_log = -probs
            grad_log[action_idx] += 1
            policy[state] += alpha * grad_log * returns[t]

    # Predict historical actions using learned policy
    historical_actions = [actions[np.argmax(policy[state])] for state in states]
    Historical_Features_df_copy = His_Features8.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features8.copy(), price_column, Fut_Features_df8.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df8[price_column] = forecast_prices

    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(policy[state])] for state in future_states]
    Fut_Features_df8['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df8)):
        action = Fut_Features_df8['Predicted_Action'][x]
        current_price = Fut_Features_df8[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df8['Profit'] = returns_forecast
    Fut_Features_df8['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df8['Position'] = positions_forecast
    Fut_Features_df8['Average_Price'] = avg_prices_forecast

    # Plot cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df8['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DQN Strategy (Feature-Based)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df8.reset_index(), Historical_Features_df_copy.reset_index()


# Define the Dueling DQN architecture
class DuelingDQN(nn.Module):
    def __init__(self, input_dim, n_actions):
        super(DuelingDQN, self).__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )

    def forward(self, x):
        x = self.feature(x)
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        q_vals = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_vals


# Experience Replay Buffer
class ReplayBufferDuelingDQN:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


# Main function using Dueling DQN
def dueling_dqn_intraday_strategy(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                  n_episodes, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01,
                                  epsilon_decay=0.995, batch_size=64, buffer_capacity=10000, lr=0.001):
    His_Features9 = Historical_Features_df.copy()
    Fut_Features_df9 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    x = Pull_Out_Viable_Features(His_Features9.copy(), 'IMB Price', 15)
    y = His_Features9[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df9.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    input_dim = x_scaled.shape[1]

    # Initialize networks and optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy_net = DuelingDQN(input_dim, n_actions).to(device)
    target_net = DuelingDQN(input_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay_buffer = ReplayBufferDuelingDQN(buffer_capacity)

    epsilon = epsilon_start

    # Training loop
    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        for t in range(len(x_scaled) - 1):
            state = torch.FloatTensor(x_scaled[t]).unsqueeze(0).to(device)
            current_price = y.iloc[t]

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action_idx = random.randint(0, n_actions - 1)
            else:
                with torch.no_grad():
                    q_values = policy_net(state)
                    action_idx = q_values.argmax().item()

            action = actions[action_idx]
            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            next_state = torch.FloatTensor(x_scaled[t + 1]).unsqueeze(0).to(device)
            done = t == len(x_scaled) - 2

            replay_buffer.push(x_scaled[t], action_idx, reward, x_scaled[t + 1], done)

            # Sample and train
            if len(replay_buffer) >= batch_size:
                states, actions_b, rewards, next_states, dones = replay_buffer.sample(batch_size)
                states = torch.FloatTensor(states).to(device)
                actions_b = torch.LongTensor(actions_b).unsqueeze(1).to(device)
                rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                next_states = torch.FloatTensor(next_states).to(device)
                dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

                q_values = policy_net(states).gather(1, actions_b)
                next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
                target_q = rewards + gamma * next_q_values * (1 - dones)

                loss = nn.MSELoss()(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Update epsilon and target network
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        target_net.load_state_dict(policy_net.state_dict())

    # Predict historical actions
    Historical_Features_df_copy = His_Features9.copy()
    historical_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for t in range(len(x_scaled)):
        state = torch.FloatTensor(x_scaled[t]).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = policy_net(state)
            action_idx = q_values.argmax().item()
        action = actions[action_idx]
        historical_actions.append(action)

        current_price = y.iloc[t]
        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    # Plot historical cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Historical Cumulative Profit')
    plt.title('Historical Cumulative Profit from Dueling DQN Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features9.copy(), price_column, Fut_Features_df9.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df9[price_column] = forecast_prices

    predicted_actions = []
    for state in future_scaled:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = policy_net(state_tensor)
            action_idx = q_values.argmax().item()
        predicted_actions.append(actions[action_idx])

    Fut_Features_df9['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df9)):
        action = Fut_Features_df9['Predicted_Action'][x]
        current_price = Fut_Features_df9[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df9['Profit'] = returns_forecast
    Fut_Features_df9['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df9['Position'] = positions_forecast
    Fut_Features_df9['Average_Price'] = avg_prices_forecast

    # Plot future cumulative profit
    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df9['Cumulative_Profit'], label='Future Cumulative Profit')
    plt.title('Future Cumulative Profit from Dueling DQN Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df9.reset_index(), Historical_Features_df_copy.reset_index()


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.buffer = []
        self.priorities = []
        self.alpha = alpha

    def add(self, experience, priority):
        self.buffer.append(experience)
        self.priorities.append(priority ** self.alpha)
        if len(self.buffer) > self.capacity:
            self.buffer.pop(0)
            self.priorities.pop(0)

    def sample(self, batch_size):
        scaled_priorities = np.array(self.priorities) / np.sum(self.priorities)
        indices = np.random.choice(len(self.buffer), batch_size, p=scaled_priorities)
        samples = [self.buffer[i] for i in indices]
        return samples


def reinforce_intraday_strategy_PER(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                                    n_episodes, alpha=0.01, gamma=0.99, buffer_capacity=1000, batch_size=64):
    His_Features10 = Historical_Features_df.copy()
    Fut_Features_df10 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    x = Pull_Out_Viable_Features(His_Features10.copy(), 'IMB Price', 15)
    y = His_Features10[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df10.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    states = np.argmax(x_scaled, axis=1)
    n_states = x_scaled.shape[1]

    policy = np.ones((n_states, n_actions)) / n_actions
    replay_buffer = PrioritizedReplayBuffer(capacity=buffer_capacity)

    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        episode_states = []
        episode_actions = []
        episode_rewards = []

        for t in range(len(states)):
            state = states[t]
            current_price = y.iloc[t]

            probs = np.exp(policy[state]) / np.sum(np.exp(policy[state]))
            action_idx = np.random.choice(n_actions, p=probs)
            action = actions[action_idx]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            episode_states.append(state)
            episode_actions.append(action_idx)
            episode_rewards.append(reward)

        # Compute returns
        returns = np.zeros(len(episode_rewards))
        G = 0
        for t in reversed(range(len(episode_rewards))):
            G = episode_rewards[t] + gamma * G
            returns[t] = G
            replay_buffer.add((episode_states[t], episode_actions[t], returns[t]), abs(returns[t]))

        # Sample from buffer and update policy
        samples = replay_buffer.sample(batch_size=min(batch_size, len(replay_buffer.buffer)))
        for state, action_idx, G in samples:
            probs = np.exp(policy[state]) / np.sum(np.exp(policy[state]))
            grad_log = -probs
            grad_log[action_idx] += 1
            policy[state] += alpha * grad_log * G

    # Historical predictions
    historical_actions = [actions[np.argmax(policy[state])] for state in states]
    Historical_Features_df_copy = His_Features10.copy()
    Historical_Features_df_copy['Predicted_Action'] = historical_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for x in range(len(Historical_Features_df_copy)):
        action = Historical_Features_df_copy['Predicted_Action'][x]
        current_price = Historical_Features_df_copy[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit with PER Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_prices, _ = Price_Forecast_CatBoost(His_Features10.copy(), price_column, Fut_Features_df10.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df10[price_column] = forecast_prices

    future_states = np.argmax(future_scaled, axis=1)
    predicted_actions = [actions[np.argmax(policy[state])] for state in future_states]
    Fut_Features_df10['Predicted_Action'] = predicted_actions

    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for x in range(len(Fut_Features_df10)):
        action = Fut_Features_df10['Predicted_Action'][x]
        current_price = Fut_Features_df10[price_column][x]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df10['Profit'] = returns_forecast
    Fut_Features_df10['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df10['Position'] = positions_forecast
    Fut_Features_df10['Average_Price'] = avg_prices_forecast

    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df10['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit with PER Strategy (Forecast)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df10.reset_index(), Historical_Features_df_copy.reset_index()


# Define the PPO Actor-Critic networks
class Actor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Actor, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Softmax(dim=-1)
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


# PPO training function
def ppo_update(actor, critic, optimizer_actor, optimizer_critic, states, actions, rewards, old_log_probs, gamma=0.99,
               eps_clip=0.2):
    states = torch.tensor(states, dtype=torch.float32)
    actions = torch.tensor(actions, dtype=torch.int64)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32)

    # Compute returns
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)

    # Normalize returns
    returns = (returns - returns.mean()) / (returns.std() + 1e-5)

    # Compute advantages
    values = critic(states).squeeze()
    advantages = returns - values.detach()

    # Update actor
    probs = actor(states)
    dist = Categorical(probs)
    new_log_probs = dist.log_prob(actions)
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantages
    actor_loss = -torch.min(surr1, surr2).mean()

    optimizer_actor.zero_grad()
    actor_loss.backward()
    optimizer_actor.step()

    # Update critic
    critic_loss = nn.MSELoss()(values, returns)
    optimizer_critic.zero_grad()
    critic_loss.backward()
    optimizer_critic.step()


# Main PPO strategy function
def ppo_intraday_strategy(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION, n_episodes,
                          gamma=0.99, lr=0.001):
    His_Features11 = Historical_Features_df.copy()
    Fut_Features_df11 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Feature preprocessing
    x = Pull_Out_Viable_Features(His_Features11.copy(), 'IMB Price', 15)
    y = His_Features11[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df11.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    input_dim = x_scaled.shape[1]
    actor = Actor(input_dim, n_actions)
    critic = Critic(input_dim)
    optimizer_actor = optim.Adam(actor.parameters(), lr=lr)
    optimizer_critic = optim.Adam(critic.parameters(), lr=lr)

    # Training loop
    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        states = []
        actions_taken = []
        rewards = []
        log_probs = []

        for t in range(len(x_scaled)):
            state = torch.tensor(x_scaled[t], dtype=torch.float32)
            probs = actor(state)
            dist = Categorical(probs)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)
            action = actions[action_idx.item()]
            current_price = y.iloc[t]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            states.append(x_scaled[t])
            actions_taken.append(action_idx.item())
            rewards.append(reward)
            log_probs.append(log_prob.item())

        ppo_update(actor, critic, optimizer_actor, optimizer_critic, states, actions_taken, rewards, log_probs, gamma)

    # Predict historical actions
    Historical_Features_df_copy = His_Features11.copy()
    historical_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_historical = []
    positions_historical = []
    avg_prices_historical = []

    for t in range(len(x_scaled)):
        state = torch.tensor(x_scaled[t], dtype=torch.float32)
        probs = actor(state)
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        historical_actions.append(action)
        current_price = y.iloc[t]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_historical.append(profit)
        positions_historical.append(position)
        avg_prices_historical.append(avg_price)

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = returns_historical
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(returns_historical)
    Historical_Features_df_copy['Position'] = positions_historical
    Historical_Features_df_copy['Average_Price'] = avg_prices_historical

    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from PPO Strategy (Historical)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features11.copy(), price_column, Fut_Features_df11.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df11[price_column] = forecast_prices

    # Predict future actions
    future_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    returns_forecast = []
    positions_forecast = []
    avg_prices_forecast = []

    for t in range(len(future_scaled)):
        state = torch.tensor(future_scaled[t], dtype=torch.float32)
        probs = actor(state)
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        future_actions.append(action)
        current_price = Fut_Features_df11[price_column].iloc[t]

        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        returns_forecast.append(profit)
        positions_forecast.append(position)
        avg_prices_forecast.append(avg_price)

    Fut_Features_df11['Predicted_Action'] = future_actions
    Fut_Features_df11['Profit'] = returns_forecast
    Fut_Features_df11['Cumulative_Profit'] = np.cumsum(returns_forecast)
    Fut_Features_df11['Position'] = positions_forecast
    Fut_Features_df11['Average_Price'] = avg_prices_forecast

    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df11['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from PPO Strategy (Forecast)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df11.reset_index(), Historical_Features_df_copy.reset_index()


# A2C-based intraday strategy function
def a2c_intraday_strategy(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                          n_episodes, gamma=0.99, lr=0.001):
    His_Features12 = Historical_Features_df.copy()
    Fut_Features_df12 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Feature preprocessing
    x = Pull_Out_Viable_Features(His_Features12.copy(), 'IMB Price', 15)
    y = His_Features12[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df12.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    input_dim = x_scaled.shape[1]

    # Initialize models
    actor = Actor(input_dim, n_actions)
    critic = Critic(input_dim)
    actor_optimizer = optim.Adam(actor.parameters(), lr=lr)
    critic_optimizer = optim.Adam(critic.parameters(), lr=lr)

    # Training loop
    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0

        for t in range(len(x_scaled)):
            state = torch.FloatTensor(x_scaled[t])
            current_price = y.iloc[t]

            probs = actor(state)
            dist = torch.distributions.Categorical(probs)
            action_idx = dist.sample()
            action = actions[action_idx.item()]

            reward, profit, position, avg_price, holding_duration = get_reward(
                action, current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            next_state = torch.FloatTensor(x_scaled[t]) if t + 1 < len(x_scaled) else state
            value = critic(state)
            next_value = critic(next_state)
            advantage = reward + gamma * next_value.item() - value.item()

            # Update actor
            actor_loss = -dist.log_prob(action_idx) * advantage
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Update critic

            target_value = torch.tensor([[reward + gamma * next_value.item()]], dtype=torch.float32)
            critic_loss = nn.MSELoss()(value, target_value)

            # critic_loss = nn.MSELoss()(value, torch.tensor([[reward + gamma * next_value.item()]]))
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

    # Predict historical actions
    Historical_Features_df_copy = His_Features12.copy()
    historical_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits = []
    positions = []
    avg_prices = []

    for t in range(len(x_scaled)):
        state = torch.FloatTensor(x_scaled[t])
        probs = actor(state)
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        historical_actions.append(action)

        current_price = y.iloc[t]
        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits.append(profit)
        positions.append(position)
        avg_prices.append(avg_price)

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = profits
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(profits)
    Historical_Features_df_copy['Position'] = positions
    Historical_Features_df_copy['Average_Price'] = avg_prices

    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from PPO Strategy (Historical)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features12.copy(), price_column, Fut_Features_df12.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df12[price_column] = forecast_prices

    # Predict future actions
    future_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits_fut = []
    positions_fut = []
    avg_prices_fut = []

    for t in range(len(future_scaled)):
        state = torch.FloatTensor(future_scaled[t])
        probs = actor(state)
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        future_actions.append(action)

        current_price = Fut_Features_df12[price_column].iloc[t]
        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits_fut.append(profit)
        positions_fut.append(position)
        avg_prices_fut.append(avg_price)

    Fut_Features_df12['Predicted_Action'] = future_actions
    Fut_Features_df12['Profit'] = profits_fut
    Fut_Features_df12['Cumulative_Profit'] = np.cumsum(profits_fut)
    Fut_Features_df12['Position'] = positions_fut
    Fut_Features_df12['Average_Price'] = avg_prices_fut

    # Plot cumulative profits
    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df12['Cumulative_Profit'], label='Forecast Cumulative Profit')
    plt.title('Cumulative Profit using A2C Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df12.reset_index(), Historical_Features_df_copy.reset_index()


# Define Actor and Critic networks
class Actor_DDPG(nn.Module):
    def __init__(self, input_dim, action_dim):
        super(Actor_DDPG, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh()  # Output in range [-1, 1]
        )

    def forward(self, x):
        return self.fc(x)


class Critic_DDPG(nn.Module):
    def __init__(self, input_dim, action_dim):
        super(Critic_DDPG, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.fc(x)


# Replay buffer
class ReplayBuffer_DDPG:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state):
        self.buffer.append((state, action, reward, next_state))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states = zip(*batch)
        return (torch.stack(states),
                torch.stack(actions),
                torch.tensor(rewards, dtype=torch.float32).unsqueeze(1),
                torch.stack(next_states))


# Ornstein-Uhlenbeck noise for exploration
class OUNoise:
    def __init__(self, action_dim, mu=0.0, theta=0.15, sigma=0.2):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dim) * self.mu

    def reset(self):
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
        self.state += dx
        return self.state


# DDPG-based intraday strategy function
def ddpg_intraday_strategy(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                           n_episodes, gamma=0.99, tau=0.005, lr=0.001, batch_size=64):
    His_Features13 = Historical_Features_df.copy()
    Fut_Features_df13 = Future_Features_df.copy()

    actions = [1, -1, 0]

    # Feature preprocessing
    x = Pull_Out_Viable_Features(His_Features13.copy(), 'IMB Price', 15)
    y = His_Features13[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df13.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    input_dim = x_scaled.shape[1]
    action_dim = 1  # Continuous action: fractional position size

    actor = Actor_DDPG(input_dim, action_dim)
    critic = Critic_DDPG(input_dim, action_dim)
    target_actor = Actor_DDPG(input_dim, action_dim)
    target_critic = Critic_DDPG(input_dim, action_dim)

    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    actor_optimizer = optim.Adam(actor.parameters(), lr=lr)
    critic_optimizer = optim.Adam(critic.parameters(), lr=lr)

    buffer = ReplayBuffer_DDPG()
    noise = OUNoise(action_dim)

    # Training loop
    for episode in range(n_episodes):
        position = 0
        avg_price = 0
        holding_duration = 0
        noise.reset()

        for t in range(len(x_scaled) - 1):
            state = torch.FloatTensor(x_scaled[t])
            next_state = torch.FloatTensor(x_scaled[t + 1])
            current_price = y.iloc[t]

            action = actor(state).detach().numpy()
            action += noise.sample()
            action = np.clip(action, -1, 1)
            action_tensor = torch.FloatTensor(action)

            reward, profit, position, avg_price, holding_duration = get_reward(
                action_tensor.item(), current_price, position, avg_price, holding_duration, MAX_POSITION
            )

            buffer.add(state, action_tensor, reward, next_state)

            if len(buffer.buffer) >= batch_size:
                states, actions, rewards, next_states = buffer.sample(batch_size)

                # Critic update
                with torch.no_grad():
                    target_actions = target_actor(next_states)
                    target_q = target_critic(next_states, target_actions)
                    y_q = rewards + gamma * target_q

                q_values = critic(states, actions)
                critic_loss = nn.MSELoss()(q_values, y_q)
                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                # Actor update
                actor_loss = -critic(states, actor(states)).mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                # Soft update target networks
                for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
                for target_param, param in zip(target_actor.parameters(), actor.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    # Predict historical actions
    Historical_Features_df_copy = His_Features13.copy()
    historical_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits = []
    positions = []
    avg_prices = []

    for t in range(len(x_scaled)):
        state = torch.FloatTensor(x_scaled[t])
        action = actor(state).detach().numpy()
        action = np.clip(action, -1, 1)[0]
        historical_actions.append(action)

        current_price = y.iloc[t]
        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits.append(profit)
        positions.append(position)
        avg_prices.append(avg_price)

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = profits
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(profits)
    Historical_Features_df_copy['Position'] = positions
    Historical_Features_df_copy['Average_Price'] = avg_prices

    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Cumulative Profit')
    plt.title('Cumulative Profit from DDPG Strategy (Historical)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features13.copy(), price_column, Fut_Features_df13.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df13[price_column] = forecast_prices

    # Predict future actions
    future_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits_fut = []
    positions_fut = []
    avg_prices_fut = []

    for t in range(len(future_scaled)):
        state = torch.FloatTensor(future_scaled[t])
        action = actor(state).detach().numpy()
        action = np.clip(action, -1, 1)[0]
        future_actions.append(action)

        current_price = Fut_Features_df13[price_column].iloc[t]
        reward, profit, position, avg_price, holding_duration = get_reward(
            action, current_price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits_fut.append(profit)
        positions_fut.append(position)
        avg_prices_fut.append(avg_price)

    Fut_Features_df13['Predicted_Action'] = future_actions
    Fut_Features_df13['Profit'] = profits_fut
    Fut_Features_df13['Cumulative_Profit'] = np.cumsum(profits_fut)
    Fut_Features_df13['Position'] = positions_fut
    Fut_Features_df13['Average_Price'] = avg_prices_fut

    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df13['Cumulative_Profit'], label='Forecast Cumulative Profit')
    plt.title('Cumulative Profit using DDPG Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df13.reset_index(), Historical_Features_df_copy.reset_index()


# Replay buffer for MBRL
class ReplayBuffer_MBRL:
    def __init__(self, capacity=10000):
        self.buffer = []
        self.capacity = capacity

    def add(self, state, action_idx, reward, next_state):
        self.buffer.append((state, action_idx, reward, next_state))
        if len(self.buffer) > self.capacity:
            self.buffer.pop(0)

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        states, action_idxs, rewards, next_states = zip(*samples)
        return (
            torch.FloatTensor(states),
            torch.LongTensor(action_idxs),
            torch.FloatTensor(rewards).unsqueeze(1),
            torch.FloatTensor(next_states)
        )


# Dynamics model: predicts next state and reward
class DynamicsModel(nn.Module):
    def __init__(self, state_dim, n_actions):
        super(DynamicsModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim + n_actions, 64),
            nn.ReLU(),
            nn.Linear(64, state_dim + 1)  # next_state + reward
        )

    def forward(self, state, action_onehot):
        x = torch.cat([state, action_onehot], dim=1)
        out = self.fc(x)
        next_state = out[:, :-1]
        reward = out[:, -1:]
        return next_state, reward


# Policy model: outputs softmax probabilities over actions
class PolicyModel(nn.Module):
    def __init__(self, state_dim, n_actions):
        super(PolicyModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
            nn.Softmax(dim=-1)
        )

    def forward(self, state):
        return self.fc(state)


# Main MBRL function
def mbrl_intraday_strategy(Historical_Features_df, Future_Features_df, price_column, MAX_POSITION,
                           n_episodes, rollout_length=5, gamma=0.99, lr=0.001, batch_size=64):
    His_Features14 = Historical_Features_df.copy()
    Fut_Features_df14 = Future_Features_df.copy()

    actions = [1, -1, 0]
    n_actions = len(actions)

    # Feature preprocessing
    x = Pull_Out_Viable_Features(His_Features14.copy(), 'IMB Price', 15)
    y = His_Features14[price_column]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_Fut = Fut_Features_df14.copy()
    x_Fut['Renewable_Generation'] = x_Fut['Embedded Solar Generation'] + x_Fut['Wind Generation']
    x_Fut = x_Fut.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    x_Fut = x_Fut[x.columns]
    future_scaled = scaler.transform(x_Fut)

    state_dim = x_scaled.shape[1]

    # Initialize models
    dynamics = DynamicsModel(state_dim, n_actions)
    policy = PolicyModel(state_dim, n_actions)
    dyn_optimizer = optim.Adam(dynamics.parameters(), lr=lr)
    pol_optimizer = optim.Adam(policy.parameters(), lr=lr)

    buffer = ReplayBuffer_MBRL()

    # Populate buffer with real data
    position = 0
    avg_price = 0
    holding_duration = 0
    for t in range(len(x_scaled) - 1):
        state = x_scaled[t]
        next_state = x_scaled[t + 1]
        price = y.iloc[t]
        action_idx = random.choice(range(n_actions))
        action = actions[action_idx]
        reward, _, position, avg_price, holding_duration = get_reward(
            action, price, position, avg_price, holding_duration, MAX_POSITION
        )
        buffer.add(state, action_idx, reward, next_state)

    # Train dynamics model
    for _ in range(n_episodes):
        if len(buffer.buffer) < batch_size:
            continue
        states, action_idxs, rewards, next_states = buffer.sample(batch_size)
        action_onehots = torch.eye(n_actions)[action_idxs]
        pred_next_states, pred_rewards = dynamics(states, action_onehots)
        loss = nn.MSELoss()(pred_next_states, next_states) + nn.MSELoss()(pred_rewards, rewards)
        dyn_optimizer.zero_grad()
        loss.backward()
        dyn_optimizer.step()

    # Train policy using imagined rollouts
    for _ in range(n_episodes):
        for _ in range(batch_size):
            state = torch.FloatTensor(random.choice(x_scaled)).unsqueeze(0)
            for _ in range(rollout_length):
                state = state.detach()
                probs = policy(state)
                dist = torch.distributions.Categorical(probs)
                action_idx = dist.sample()
                action_onehot = torch.eye(n_actions)[action_idx.item()].unsqueeze(0)
                next_state, reward = dynamics(state, action_onehot)
                advantage = reward.item()
                log_prob = torch.log(probs.squeeze(0)[action_idx])
                pol_loss = -log_prob * advantage
                pol_optimizer.zero_grad()
                pol_loss.backward()
                pol_optimizer.step()
                state = next_state

    # Predict historical actions
    Historical_Features_df_copy = His_Features14.copy()
    historical_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits = []
    positions = []
    avg_prices = []

    for t in range(len(x_scaled)):
        state = torch.FloatTensor(x_scaled[t])
        probs = policy(state.unsqueeze(0))
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        historical_actions.append(action)
        price = y.iloc[t]
        _, profit, position, avg_price, holding_duration = get_reward(
            action, price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits.append(profit)
        positions.append(position)
        avg_prices.append(avg_price)

    Historical_Features_df_copy['Predicted_Action'] = historical_actions
    Historical_Features_df_copy['Profit'] = profits
    Historical_Features_df_copy['Cumulative_Profit'] = np.cumsum(profits)
    Historical_Features_df_copy['Position'] = positions
    Historical_Features_df_copy['Average_Price'] = avg_prices

    plt.figure(figsize=(14, 6))
    plt.plot(Historical_Features_df_copy['Cumulative_Profit'], label='Historical Cumulative Profit')
    plt.title('Cumulative Profit using MBRL Strategy')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Forecast future prices
    forecast_prices, _ = Price_Forecast_CatBoost(His_Features14.copy(), price_column, Fut_Features_df14.copy(), 22, 0.8,
                                                 200)
    Fut_Features_df14[price_column] = forecast_prices

    # Forecast future actions
    future_actions = []
    position = 0
    avg_price = 0
    holding_duration = 0
    profits_fut = []
    positions_fut = []
    avg_prices_fut = []

    for t in range(len(future_scaled)):
        state = torch.FloatTensor(future_scaled[t])
        probs = policy(state.unsqueeze(0))
        action_idx = torch.argmax(probs).item()
        action = actions[action_idx]
        future_actions.append(action)
        price = Fut_Features_df14[price_column].iloc[t]
        _, profit, position, avg_price, holding_duration = get_reward(
            action, price, position, avg_price, holding_duration, MAX_POSITION
        )
        profits_fut.append(profit)
        positions_fut.append(position)
        avg_prices_fut.append(avg_price)

    Fut_Features_df14['Predicted_Action'] = future_actions
    Fut_Features_df14['Profit'] = profits_fut
    Fut_Features_df14['Cumulative_Profit'] = np.cumsum(profits_fut)
    Fut_Features_df14['Position'] = positions_fut
    Fut_Features_df14['Average_Price'] = avg_prices_fut

    plt.figure(figsize=(14, 6))
    plt.plot(Fut_Features_df14['Cumulative_Profit'], label='Forecast Cumulative Profit')
    plt.title('Cumulative Profit using MBRL Strategy (Forecast)')
    plt.xlabel('Time Step')
    plt.ylabel('Profit (£)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return Fut_Features_df14.reset_index(), Historical_Features_df_copy.reset_index()


if __name__ == '__main__':

    IMB_Zema_Curve = 'EU.EL.ALL.ELEXON.SBP.SPOT'
    IMB_Features = Create_Features(IMB_Zema_Curve, 'DIV_PRICE', 'IMB Price')
    Future_Features_df_IMB = Future_Features(IMB_Zema_Curve, 'DIV_PRICE', '2_week_lag')

    Future_Features_Q_Table_Features, Historical_Features_Q_Table_Features = q_learning_intraday_strategy_current_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        alpha=0.1,
        gamma=0.9, epsilon=0.1)

    Future_Features_Q_Table_Next_Features, Historical_Features_Q_Table_Next_Features = q_learning_intraday_strategy_next_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        alpha=0.1,
        gamma=0.9, epsilon=0.1)

    Future_Features_Q_Table_Prices, Historical_Features_Q_Table_Prices = q_learning_intraday_strategy_next_price(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        alpha=0.1,
        gamma=0.9, epsilon=0.1)

    Future_Features_Sarsa_Next_Features, Historical_Features_Sarsa_Next_Features = sarsa_intraday_strategy_next_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        alpha=0.1,
        gamma=0.9, epsilon=0.1)

    Future_Features_DQN_Next_Features, Historical_Features_DQN_Next_Features = dqn_intraday_strategy2(IMB_Features,
                                                                                                      Future_Features_df_IMB,
                                                                                                      'IMB Price', 50,
                                                                                                      n_episodes=1,
                                                                                                      gamma=0.9,
                                                                                                      epsilon=0.1)

    Future_Features_E_SARSA_Next_Features, Historical_Features_E_SARSA_Next_Features = expected_sarsa_intraday_strategy_next_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        gamma=0.9, epsilon=0.1)

    Future_Features_Q_Table_2_Next_Features, Historical_Features_Q_Table_2_Next_Features = double_q_learning_intraday_strategy_next_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1,
        gamma=0.9, epsilon=0.1)

    Future_Features_REINFORCE_Next_Features, Historical_Features_REINFORCE_Next_Features = reinforce_intraday_strategy_next_state(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1, alpha=0.01,
        gamma=0.9)

    Future_Features_D_DQN_Next_Features, Historical_Features_D_DQN_Next_Features = dueling_dqn_intraday_strategy(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01,
        epsilon_decay=0.995, batch_size=64, buffer_capacity=10000, lr=0.001)

    Future_Features_Prioritized_Exp_Replay_Next_Features, Historical_Features_Prioritized_Exp_Replay_Next_Features = reinforce_intraday_strategy_PER(
        IMB_Features,
        Future_Features_df_IMB,
        'IMB Price', 50, n_episodes=1, alpha=0.01, gamma=0.99, buffer_capacity=1000, batch_size=64)

    Future_Features_PPO_Next_Features, Historical_Features_PPO_Next_Features = ppo_intraday_strategy(IMB_Features,
                                                                                                     Future_Features_df_IMB,
                                                                                                     'IMB Price', 50,
                                                                                                     n_episodes=1,
                                                                                                     gamma=0.99,
                                                                                                     lr=0.001)

    Future_Features_A2C_Next_Features, Historical_Features_A2C_Next_Features = a2c_intraday_strategy(IMB_Features,
                                                                                                     Future_Features_df_IMB,
                                                                                                     'IMB Price', 50,
                                                                                                     n_episodes=1,
                                                                                                     gamma=0.99,
                                                                                                     lr=0.001)

    Future_Features_DDPG_Next_Features, Historical_Features_DDPG_Next_Features = ddpg_intraday_strategy(IMB_Features,
                                                                                                        Future_Features_df_IMB,
                                                                                                        'IMB Price', 50,
                                                                                                        n_episodes=1,
                                                                                                        gamma=0.99,
                                                                                                        tau=0.005,
                                                                                                        lr=0.001,
                                                                                                        batch_size=64)

    Future_Features_MBRL_Next_Features, Historical_Features_MBRL_Next_Features = mbrl_intraday_strategy(IMB_Features,
                                                                                                        Future_Features_df_IMB,
                                                                                                        'IMB Price', 50,
                                                                                                        n_episodes=1,
                                                                                                        rollout_length=5,
                                                                                                        gamma=0.99,
                                                                                                        lr=0.001,
                                                                                                        batch_size=64)

