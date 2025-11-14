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

import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')
from Power_Features import Create_Features, Future_Features

import warnings
warnings.simplefilter("ignore")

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

def Winters_Holts(prices):

    Forecast_df = pd.DataFrame()
    for col in prices.columns:

        model = ExponentialSmoothing(prices[col], trend='add', seasonal='add', seasonal_periods=5)
        fit = model.fit()
        forecast = fit.forecast(100)
        Forecast_df[col] = forecast

    Forecast_df = Forecast_df.reset_index(drop=True)

    return Forecast_df

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.fc(x)

def Bidding_Strategy_Reinforce(data, product, forecast_data, episodes, gamma):
    bid_level_meanings = {
        0: "Very Low Bid",
        1: "Low Bid",
        2: "Moderately Low Bid",
        3: "Slightly Low Bid",
        4: "Medium Bid",
        5: "Slightly High Bid",
        6: "Moderately High Bid",
        7: "High Bid",
        8: "Very High Bid",
        9: "Aggressive Bid"
    }

    data['Date'] = pd.to_datetime(data['Date'], dayfirst=True)

    data = data[data['Product']==product]

    df_pivot = data.pivot(index='Date', columns='Product', values=[
        'Bid_Price', 'Bid_Volume', 'Market_Price', 'Profit',
    ])
    df_pivot.dropna(inplace=True)

    features_input = pd.concat([
        df_pivot['Bid_Price'],
        df_pivot['Bid_Volume'],
        df_pivot['Market_Price'],
    ], axis=1).values

    scaler = StandardScaler()
    features = scaler.fit_transform(features_input)

    state_dim = features.shape[1]
    action_dim = 10

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=0.001)

    cumulative_rewards = []
    episode_profits = []

    for episode in range(episodes):
        log_probs = []
        episode_rewards = []
        episode_profit = 0

        for t in range(len(features)):
            state = torch.FloatTensor(features[t])
            action_probs = policy(state)
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)

            bid_level = action.item()

            bid_prices = df_pivot['Bid_Price'].iloc[t].values
            bid_volumes = df_pivot['Bid_Volume'].iloc[t].values
            market_prices = df_pivot['Market_Price'].iloc[t].values

            profit = np.mean((market_prices - bid_prices) * bid_volumes)
            reward = profit * (bid_level + 1) / action_dim

            log_probs.append(log_prob)
            episode_rewards.append(reward)
            episode_profit += profit

        G = 0
        discounted_rewards = []
        for r in reversed(episode_rewards):
            G = r + gamma * G
            discounted_rewards.insert(0, G)

        discounted_rewards = torch.FloatTensor(discounted_rewards)
        log_probs = torch.stack(log_probs)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-5)

        loss = -torch.sum(log_probs * discounted_rewards)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        cumulative_rewards.append(np.sum(episode_rewards))
        episode_profits.append(episode_profit)

    plt.figure(figsize=(10, 5))
    plt.plot(cumulative_rewards)
    plt.title("Cumulative Rewards Over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.show()

    average_hist_bid_market_diff = np.mean(data['Bid_Price'].values - data['Market_Price'].values)

    print(f"Historical Training for {product} using REINFORCE")
    print(f"Average Historical Bid vs Market Price Difference: £{average_hist_bid_market_diff:,.2f}")
    print(f"Total Profit (Historical Data): £{np.sum(episode_profits):,.2f}")

    forecast_data['Date'] = pd.to_datetime(forecast_data['Date'], dayfirst=True)

    forecast_data = forecast_data[forecast_data['Product']==product]

    forecast_pivot = forecast_data.pivot(index='Date', columns='Product', values=[
        'Forecast_Bid_Price', 'Forecast_Bid_Volume', 'Forecast_Market_Price'
    ])
    forecast_pivot.dropna(inplace=True)

    forecast_features = forecast_pivot.values
    normalized_forecast_features = scaler.transform(forecast_features)

    predicted_bid_levels = []
    bid_level_descriptions = []
    recommended_bid_prices = []

    for t in range(len(normalized_forecast_features)):
        state = torch.FloatTensor(normalized_forecast_features[t])
        action_probs = policy(state)
        action = torch.argmax(action_probs).item()

        predicted_bid_levels.append(action)
        bid_level_descriptions.append(bid_level_meanings[action])

        market_price = forecast_pivot.iloc[t]['Forecast_Market_Price'].mean()
        recommended_price = market_price * (1 - 0.05 + 0.01 * action)
        recommended_bid_prices.append(recommended_price)


    product_col = forecast_pivot['Forecast_Market_Price'].columns[0]
    volume_col = forecast_pivot['Forecast_Bid_Volume'].columns[0]

    prediction_df = pd.DataFrame({
        'Date': forecast_pivot.index,
        'Bid_Level_Description': bid_level_descriptions,
        'Predicted_Bid_Level': np.array(predicted_bid_levels).flatten(),
        'Recommended_Bid_Price': recommended_bid_prices,
        'Predicted_Bid_Volume': forecast_pivot['Forecast_Bid_Volume'][volume_col].values,
        'Predicted_Market_Price': forecast_pivot['Forecast_Market_Price'][product_col].values
    })

    prediction_df['Potential Profit'] = (prediction_df['Predicted_Market_Price'] -
                                         prediction_df['Recommended_Bid_Price']) * prediction_df['Predicted_Bid_Volume']

    prediction_df['Bid_Market_Diff'] = prediction_df['Recommended_Bid_Price'] - prediction_df['Predicted_Market_Price']

    cumulative_forecast_profit = np.cumsum(prediction_df['Potential Profit'].values)
    average_bid_market_diff = np.mean(prediction_df['Bid_Market_Diff'].values)

    print("\n")
    print(f"REINFORCE Bidding Strategy for {product}")
    print(f"Estimated average Recommended Bid vs Expected Market Price Spread: £{average_bid_market_diff:,.2f}")
    print(f"Forecast Profit for {product} Bidding Strategy: £{cumulative_forecast_profit[-1]:,.2f}")

    plt.figure(figsize=(10, 5))
    plt.plot(cumulative_forecast_profit)
    plt.title("Forecast Profit using REINFORCE")
    plt.xlabel("Episode")
    plt.ylabel("Profit")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(prediction_df['Recommended_Bid_Price'], label='Forecast Bid Price')
    plt.plot(prediction_df['Predicted_Market_Price'], label='Forecast Market Price')
    plt.title(f"Forecast Bidding Performance for {product} using REINFORCE")
    plt.xlabel("Episode")
    plt.ylabel("Price (£/MWh)")
    plt.legend()
    plt.grid(True)
    plt.show()

    print(prediction_df)

    return prediction_df


# Custom Battery Environment
class BatteryEnv(gym.Env):
    def __init__(self, data, grid_max_power=50.0, degradation_rate=0.001):
        super(BatteryEnv, self).__init__()
        self.data = data.reset_index(drop=True)
        self.max_steps = len(data)
        self.current_step = 0
        self.soc = 0
        self.capacity = 100.0
        self.grid_max_power = grid_max_power
        self.degradation_rate = degradation_rate

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.soc = 0
        self.capacity = 100.0
        features = self.data.loc[self.current_step, [
            "Electricity_Price", "Temperature", "Solar_Irradiance", "Demand"
        ]].values
        obs = np.concatenate(([self.soc], features)).astype(np.float32)
        return obs, {}

    def step(self, action):
        row = self.data.loc[self.current_step]
        price = row["Electricity_Price"]
        solar = row["Solar_Irradiance"]
        demand = row["Demand"]

        power = float(action[0]) * 10
        power = np.clip(power, -self.grid_max_power, self.grid_max_power)
        efficiency = 0.95
        reward = 0.0

        if power > 0:
            energy_out = min(power, self.soc)
            reward = energy_out * price * efficiency
            self.soc -= energy_out
        elif power < 0:
            energy_in = min(-power, self.capacity - self.soc)
            reward = -energy_in * price / efficiency
            self.soc += energy_in

        # Apply degradation
        self.capacity -= self.degradation_rate * abs(power)
        self.capacity = max(self.capacity, 10.0)

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        next_row = self.data.loc[self.current_step % self.max_steps, [
            "Electricity_Price", "Temperature", "Solar_Irradiance", "Demand"
        ]].values
        next_state = np.concatenate(([self.soc], next_row)).astype(np.float32)
        return next_state, reward, terminated, truncated, {}

    def render(self, mode='human'):
        pass

class BatteryEnv2(gym.Env):
    def __init__(self, data, grid_max_power=50.0, degradation_rate=0.001, risk_penalty_factor=0.1):
        super(BatteryEnv2, self).__init__()
        self.data = data.reset_index(drop=True)
        self.max_steps = len(data)
        self.current_step = 0
        self.soc = 0.0  # Initial SOC set to 0
        self.capacity = 100.0
        self.grid_max_power = grid_max_power
        self.degradation_rate = degradation_rate
        self.risk_penalty_factor = risk_penalty_factor

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.soc = 0.0  # Reset SOC to 0
        self.capacity = 100.0
        features = self.data.loc[self.current_step, [
            "Electricity_Price", "Temperature", "Solar_Irradiance", "Demand"
        ]].values
        obs = np.concatenate(([self.soc], features)).astype(np.float32)
        return obs, {}

    def step(self, action):
        row = self.data.loc[self.current_step]
        price = row["Electricity_Price"]
        solar = row["Solar_Irradiance"]
        demand = row["Demand"]

        power = float(action[0]) * 10
        power = np.clip(power, -self.grid_max_power, self.grid_max_power)
        efficiency = 0.95
        reward = 0.0

        # Risk-aware penalty for aggressive discharging
        if self.current_step + 1 < self.max_steps:
            future_row = self.data.loc[self.current_step + 1]
            future_temp = future_row["Temperature"]
            future_solar = future_row["Solar_Irradiance"]
            future_demand = future_row["Demand"]

            current_solar = solar
            current_demand = demand

            risky_temp = future_temp < 5.0
            solar_drop = abs((future_solar - current_solar)/current_solar)>0.25
            demand_rise = future_demand > 400

            if power > 0 and (risky_temp or solar_drop or demand_rise):
                risk_penalty = self.risk_penalty_factor * power
                reward -= risk_penalty

        # Reward logic
        if power > 0:
            energy_out = min(power, self.soc)
            reward += energy_out * price * efficiency
            self.soc -= energy_out
        elif power < 0:
            energy_in = min(-power, self.capacity - self.soc)
            reward += -energy_in * price / efficiency
            self.soc += energy_in

        # Apply degradation
        self.capacity -= self.degradation_rate * abs(power)
        self.capacity = max(self.capacity, 10.0)

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        next_row = self.data.loc[self.current_step % self.max_steps, [
            "Electricity_Price", "Temperature", "Solar_Irradiance", "Demand"
        ]].values
        next_state = np.concatenate(([self.soc], next_row)).astype(np.float32)
        return next_state, reward, terminated, truncated, {}

    def render(self, mode='human'):
        pass

def BESS_Strategy_Original(historical_data, forecast_data):
    # Train PPO on historical data
    env = BatteryEnv(historical_data)
    check_env(env, warn=False)
    model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=5000)

    obs, _ = env.reset()
    rewards, socs, capacities, actions = [], [], [], []

    for _ in range(env.max_steps):
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        socs.append(env.soc)
        capacities.append(env.capacity)
        actions.append(action[0])
        if terminated or truncated:
            break

    actions = [x * -10 for x in actions]

    forecast_data['Battery_SOC'] = socs
    forecast_data['Actions'] = actions
    forecast_data['Capacity'] = capacities
    #forecast_data.to_csv('Forecast_BESS_Strategy.csv')
    #print(forecast_data)

    print(f"Expected total profit (Original Strategy): £{sum(rewards):.2f}")
    plt.figure(figsize=(12, 12))
    plt.subplot(6, 1, 1)
    plt.plot(np.cumsum(rewards), label="Reward", color='red')
    plt.title("Expected Rewards Over Time (Original Strategy)")
    plt.ylabel("Reward (£/MWh)")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 2)
    plt.plot(socs, label="State of Charge", color='orange')
    plt.ylabel("Battery State of Charge (kW)")
    plt.grid(True)
    plt.legend(loc='lower left')
    plt.tight_layout()

    plt.subplot(6, 1, 3)
    plt.plot(actions, label="Action", color='green')
    plt.ylabel("Charging Actions (kW)")
    plt.grid(True)
    plt.legend(loc='lower left')
    plt.tight_layout()

    plt.subplot(6, 1, 4)
    plt.plot(forecast_data['Demand'].values, label="Demand", color='blue')
    plt.ylabel("Demand (MW)")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 5)
    plt.plot(forecast_data['Solar_Irradiance'].values, label="Solar Irradiance", color='blue')
    plt.ylabel("Solar Irradiance")
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 6)
    plt.plot(forecast_data['Temperature'].values, label="Temperature", color='blue')
    plt.xlabel("Time Step (HH Period)")
    plt.ylabel("Temperature")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.show()

    return forecast_data

def BESS_Strategy_Improved(historical_data, forecast_data):
    # Train PPO on historical data
    env = BatteryEnv2(historical_data)
    check_env(env, warn=False)
    model1 = PPO("MlpPolicy", env, verbose=0)
    model1.learn(total_timesteps=5000)

    obs, _ = env.reset()
    rewards, socs, capacities, actions = [], [], [], []

    for _ in range(env.max_steps):
        action, _ = model1.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        socs.append(env.soc)
        capacities.append(env.capacity)
        actions.append(action[0])
        if terminated or truncated:
            break

    actions = [x * 10 for x in actions]

    forecast_data['Battery_SOC'] = socs
    forecast_data['Actions'] = actions
    forecast_data['Capacity'] = capacities
    #forecast_data.to_csv('Forecast_BESS_Strategy_Improved.csv')
    #print(forecast_data)

    print(f"Expected total profit (Improved Strategy): £{sum(rewards):.2f}")
    plt.figure(figsize=(12, 12))
    plt.subplot(6, 1, 1)
    plt.plot(np.cumsum(rewards), label="Reward", color='red')
    plt.title("Expected Rewards Over Time (Original Strategy)")
    plt.ylabel("Reward (£/MWh)")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 2)
    plt.plot(socs, label="State of Charge", color='orange')
    plt.ylabel("Battery State of Charge (kW)")
    plt.grid(True)
    plt.legend(loc='lower left')
    plt.tight_layout()

    plt.subplot(6, 1, 3)
    plt.plot(actions, label="Action", color='green')
    plt.ylabel("Charging Actions (kW)")
    plt.grid(True)
    plt.legend(loc='lower left')
    plt.tight_layout()

    plt.subplot(6, 1, 4)
    plt.plot(forecast_data['Demand'].values, label="Demand", color='blue')
    plt.ylabel("Demand (MW)")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 5)
    plt.plot(forecast_data['Solar_Irradiance'].values, label="Solar Irradiance", color='blue')
    plt.ylabel("Solar Irradiance")
    plt.legend(loc='lower left')

    plt.subplot(6, 1, 6)
    plt.plot(forecast_data['Temperature'].values, label="Temperature", color='blue')
    plt.xlabel("Time Step (HH Period)")
    plt.ylabel("Temperature")
    plt.grid(True)
    plt.legend(loc='lower left')

    plt.show()

    return forecast_data

if __name__ == '__main__':


    historical_bidding = pd.read_csv("historical_bidding_data.csv",parse_dates=True)
    forecast_bidding = pd.read_csv("forecast_bidding_data.csv", parse_dates=True)

    # Train the policy using historical data (N2EX, UK APX and UK Elexon Imbalance are product options)
    trained_policy = Bidding_Strategy_Reinforce(historical_bidding, 'N2EX', forecast_bidding,100, 0.99)

    """
    historical_data = pd.read_excel('updated_historical_data.xlsx')
    forecast_data = pd.read_excel('updated_forecast_data.xlsx')

    BESS_Strategy_Original(historical_data,forecast_data)
    BESS_Strategy_Improved(historical_data,forecast_data)
    """
