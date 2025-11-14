import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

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


def Create_Raw_Input_Date(Zema_Curve, refSource, column_rename):
    Features = Create_Features(Zema_Curve, refSource, column_rename)
    Future_Features_df = Future_Features(Zema_Curve, refSource, '2_week_lag')

    return Features, Future_Features_df


def Format_Raw_Data(Features, Future_Features_df, price_column_name):
    Forecast_Prices_CTB, MAE_CTB = Price_Forecast_CatBoost(
        Features, price_column_name, Future_Features_df_IMB, 23, 0.8, 200)

    Historical_Features = Features.copy()
    Historical_Features = Historical_Features[
        ['Embedded Solar Generation', 'National Demand', 'Wind Generation', 'shortwave_radiation',
         'temperature_2m', price_column_name]]

    Historical_Features['Battery_Degradation'] = 0.001
    Historical_Features['Grid_Limit'] = 50
    Historical_Features['Renewable_Generation'] = Historical_Features['Embedded Solar Generation'] + \
                                                  Historical_Features['Wind Generation']

    Historical_Features = Historical_Features.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    Historical_Features = Historical_Features.rename(
        columns={price_column_name: 'Electricity_Price', 'temperature_2m': 'Temperature',
                 'shortwave_radiation': 'Solar_Irradiance', 'National Demand': 'Demand'})

    Future_Feature = Future_Features_df.copy()
    Future_Feature = Future_Feature[
        ['Embedded Solar Generation', 'National Demand', 'Wind Generation', 'shortwave_radiation',
         'temperature_2m']]

    Future_Feature[price_column_name] = Forecast_Prices_CTB

    Future_Feature['Battery_Degradation'] = 0.001
    Future_Feature['Grid_Limit'] = 50
    Future_Feature['Renewable_Generation'] = Future_Feature['Embedded Solar Generation'] + \
                                             Future_Feature['Wind Generation']
    Future_Feature = Future_Feature.drop(columns=['Embedded Solar Generation', 'Wind Generation'])
    Future_Feature = Future_Feature.rename(
        columns={price_column_name: 'Electricity_Price', 'temperature_2m': 'Temperature',
                 'shortwave_radiation': 'Solar_Irradiance', 'National Demand': 'Demand'})

    Future_Feature = Future_Feature[Historical_Features.columns]

    return Historical_Features, Future_Feature, MAE_CTB


class BatteryEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(
            self,
            data,
            grid_max_power=50.0,  # kW (both charge and discharge limits)
            capacity_kwh=100.0,  # kWh
            round_trip_efficiency=0.95,  # η_rt
            degradation_per_kwh=1e-5,  # capacity loss per kWh throughput
            risk_penalty_factor=0.5,  # penalty per kWh discharged in risky future
            dt_hours=1.0,  # time step in hours
            soc_init=0.0  # kWh
    ):
        super().__init__()
        self.data = data.reset_index(drop=True)
        self.max_steps = len(self.data)
        self.current_step = 0

        self.capacity = float(capacity_kwh)
        self.soc = float(np.clip(soc_init, 0.0, self.capacity))
        self.grid_max_power = float(grid_max_power)
        self.dt = float(dt_hours)

        # Split round-trip efficiency: η_ch * η_dis = η_rt
        # For simplicity use symmetric split:
        self.eta_ch = np.sqrt(round_trip_efficiency)
        self.eta_dis = np.sqrt(round_trip_efficiency)

        self.degradation_per_kwh = float(degradation_per_kwh)
        self.risk_penalty_factor = float(risk_penalty_factor)

        # Actions: [-1, 1] maps to [-Pmax, +Pmax] (kW)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        # Observations: [SOC, price, temp, irradiance, demand, renewable] (SOC in kWh)
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(6,), dtype=np.float32)

    def _get_obs(self):
        row = self.data.loc[self.current_step, [
            'Electricity_Price', 'Temperature', 'Solar_Irradiance', 'Demand', 'Renewable_Generation'
        ]].values
        return np.concatenate(([self.soc], row)).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.capacity = float(self.capacity)  # keep last capacity or reset if you prefer
        self.soc = float(np.clip(self.soc, 0.0, self.capacity))  # keep current SOC or reset to 0 if you prefer
        # If you want a hard reset each episode, uncomment:
        # self.capacity = 100.0
        # self.soc = 0.0
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        # Read current row
        row = self.data.loc[self.current_step]
        price = float(row['Electricity_Price'])
        future_info_available = (self.current_step + 1) < self.max_steps

        # Map action to power command in kW
        p_cmd = float(np.clip(action[0], -1.0, 1.0)) * self.grid_max_power

        # Energy variables (kWh in this step)
        E_in = 0.0  # grid energy bought (charging)
        E_out = 0.0  # grid energy sold (discharging)
        delta_soc = 0.0
        revenue = 0.0
        cost = 0.0

        # ----- Charging -----
        if p_cmd < 0:
            E_in_cmd = (-p_cmd) * self.dt  # kWh requested from grid
            E_in_max = max(0.0, (self.capacity - self.soc) / self.eta_ch)
            E_in = min(E_in_cmd, E_in_max)

            delta_soc = self.eta_ch * E_in  # kWh stored
            cost = price * E_in  # pay for grid energy
        # ----- Discharging -----
        elif p_cmd > 0:
            E_out_cmd = p_cmd * self.dt  # kWh requested to the grid
            E_out_max = max(0.0, self.soc * self.eta_dis)
            E_out = min(E_out_cmd, E_out_max)

            delta_soc = - E_out / self.eta_dis  # kWh removed from battery
            revenue = price * E_out  # earn from energy delivered to grid

        # Update SOC (clamped for numerical stability)
        prev_soc = self.soc
        self.soc = float(np.clip(self.soc + delta_soc, 0.0, self.capacity))

        # Base reward
        reward = revenue - cost

        # Risk-aware penalty: only if actual discharge energy is sent to grid
        if future_info_available and E_out > 1e-12:
            future_row = self.data.loc[self.current_step + 1]
            risky_temp = (future_row['Temperature'] < 8.0) or (future_row['Temperature'] > 25.0)
            solar_night = (future_row['Solar_Irradiance'] < 50)
            high_demand = (future_row['Demand'] > 35000)
            high_renewable_generation = (future_row['Renewable_Generation'] > 7000) or (
                        future_row['Renewable_Generation'] < 1000)

            if risky_temp or solar_night or high_demand or high_renewable_generation:
                # Penalty proportional to energy actually dispatched
                reward -= self.risk_penalty_factor * E_out

        # Capacity degradation based on throughput (only if energy moved)
        throughput_kwh = E_in + E_out  # grid-side throughput
        if throughput_kwh > 1e-12:
            self.capacity = max(10.0, self.capacity - self.degradation_per_kwh * throughput_kwh)
            # Ensure SOC never exceeds capacity after degradation
            if self.soc > self.capacity:
                self.soc = self.capacity

        # Advance step
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False  # You can add time limits if needed

        # Next observation
        if not terminated:
            obs = self._get_obs()
        else:
            # On termination, opinionated choice: repeat last obs or return zeros.
            # Returning last obs keeps SB3 calmer.
            obs = np.concatenate(([self.soc], row[[
                'Electricity_Price', 'Temperature', 'Solar_Irradiance', 'Demand', 'Renewable_Generation'
            ]].values)).astype(np.float32)

        # Useful diagnostics in info
        info = {
            'delta_soc_kwh': float(self.soc - prev_soc),
            'soc_kwh': float(self.soc),
            'capacity_kwh': float(self.capacity),
            'grid_energy_in_kwh': float(E_in),
            'grid_energy_out_kwh': float(E_out),
            'throughput_kwh': float(throughput_kwh),
            'revenue': float(revenue),
            'cost': float(cost),
            'price': float(price)
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self, mode='human'):
        pass


def BESS_Strategy(historical_data, forecast_data):
    historical_dates = historical_data.index.values
    forecast_dates = forecast_data.index.values

    # Train PPO on historical data
    env = BatteryEnv(historical_data)
    check_env(env, warn=False)
    model1 = PPO('MlpPolicy', env, verbose=0)
    model1.learn(total_timesteps=5000)

    # ---- Evaluate on historical data ----
    env_hist = BatteryEnv(historical_data)
    obs_hist, _ = env_hist.reset()

    records_hist = []
    # First step (t=0) — log initial state
    records_hist.append({
        'Battery_SOC': env_hist.soc,
        'Capacity': env_hist.capacity,
        'Action': 0.0,
        'Reward': 0.0,
        'Delta_SOC': 0.0,
        'Grid_Energy_In_kWh': 0.0,
        'Grid_Energy_Out_kWh': 0.0
    })

    for _ in range(1, env_hist.max_steps):
        action, _ = model1.predict(obs_hist)
        obs_hist, reward_hist, terminated_hist, truncated_hist, info_hist = env_hist.step(action)
        records_hist.append({
            'Battery_SOC': info_hist['soc_kwh'],
            'Capacity': info_hist['capacity_kwh'],
            'Action': float(action[0]) * env_hist.grid_max_power,  # kW command for transparency
            'Reward': reward_hist,
            'Delta_SOC': info_hist['delta_soc_kwh'],
            'Grid_Energy_In_kWh': info_hist['grid_energy_in_kwh'],
            'Grid_Energy_Out_kWh': info_hist['grid_energy_out_kwh']
        })
        if terminated_hist or truncated_hist:
            break

    hist_arr = {k: [r[k] for r in records_hist] for k in records_hist[0]}
    historical_data = historical_data.copy()
    historical_data['Battery_SOC'] = hist_arr['Battery_SOC']
    historical_data['Actions_kW'] = hist_arr['Action']
    historical_data['Capacity'] = hist_arr['Capacity']
    historical_data['Rewards'] = hist_arr['Reward']
    historical_data['Delta_SOC_kWh'] = hist_arr['Delta_SOC']
    historical_data['Grid_Energy_In_kWh'] = hist_arr['Grid_Energy_In_kWh']
    historical_data['Grid_Energy_Out_kWh'] = hist_arr['Grid_Energy_Out_kWh']
    historical_data['Cumulative_Rewards'] = np.cumsum(historical_data['Rewards'])
    Historical_Profits = float(np.sum(historical_data['Rewards']))

    # ---- Forecast simulation ----
    env_f = BatteryEnv(forecast_data)
    obs_f, _ = env_f.reset()

    records_f = []
    records_f.append({
        'Battery_SOC': env_f.soc,
        'Capacity': env_f.capacity,
        'Action': 0.0,
        'Reward': 0.0,
        'Delta_SOC': 0.0,
        'Grid_Energy_In_kWh': 0.0,
        'Grid_Energy_Out_kWh': 0.0
    })

    for _ in range(1, env_f.max_steps):
        action, _ = model1.predict(obs_f)
        obs_f, reward_f, terminated_f, truncated_f, info_f = env_f.step(action)
        records_f.append({
            'Battery_SOC': info_f['soc_kwh'],
            'Capacity': info_f['capacity_kwh'],
            'Action': float(action[0]) * env_f.grid_max_power,
            'Reward': reward_f,
            'Delta_SOC': info_f['delta_soc_kwh'],
            'Grid_Energy_In_kWh': info_f['grid_energy_in_kwh'],
            'Grid_Energy_Out_kWh': info_f['grid_energy_out_kwh']
        })
        if terminated_f or truncated_f:
            break

    fc_arr = {k: [r[k] for r in records_f] for k in records_f[0]}
    forecast_data = forecast_data.copy()
    forecast_data['Battery_SOC'] = fc_arr['Battery_SOC']
    forecast_data['Actions_kW'] = fc_arr['Action']
    forecast_data['Capacity'] = fc_arr['Capacity']
    forecast_data['Rewards'] = fc_arr['Reward']
    forecast_data['Delta_SOC_kWh'] = fc_arr['Delta_SOC']
    forecast_data['Grid_Energy_In_kWh'] = fc_arr['Grid_Energy_In_kWh']
    forecast_data['Grid_Energy_Out_kWh'] = fc_arr['Grid_Energy_Out_kWh']
    forecast_data['Cumulative_Rewards'] = np.cumsum(forecast_data['Rewards'])
    Forecast_Profits = float(np.sum(forecast_data['Rewards']))

    historical_data = historical_data.reset_index(drop=True)
    forecast_data = forecast_data.reset_index(drop=True)

    historical_data['Datetime'] = historical_dates
    forecast_data['Datetime'] = forecast_dates

    return historical_data, forecast_data, Historical_Profits, Forecast_Profits


if __name__ == '__main__':


    # Imbalance Predictions
    IMB_Features, Future_Features_df_IMB = Create_Raw_Input_Date('EU.EL.ALL.ELEXON.SBP.SPOT', 'DIV_PRICE', 'IMB Price')

    IMB_Features.to_csv('IMBFeatures.csv')
    Future_Features_df_IMB.to_csv('IMB_FutFeatures.csv')
    print(IMB_Features, Future_Features_df_IMB)
    print(IMB_Features.columns, Future_Features_df_IMB.columns)

    IMB_Historical_Features, IMB_Future_Features, MAE_CTB_IMB = Format_Raw_Data(IMB_Features, Future_Features_df_IMB,'IMB Price')

    historical_data_IMB, forecast_data_IMB, Historical_Profits_IMB, Forecast_Profits_IMB = BESS_Strategy(
        IMB_Historical_Features, IMB_Future_Features)

    """
    IMB_Features = pd.read_csv(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio\IMBFeatures.csv')
    IMB_Features = IMB_Features.set_index('Datetime')
    IMB_Features.index = pd.to_datetime(IMB_Features.index)

    Future_Features_df_IMB = pd.read_csv(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio\IMB_FutFeatures.csv')
    Future_Features_df_IMB = Future_Features_df_IMB.set_index(Future_Features_df_IMB.columns[0])
    Future_Features_df_IMB.index = pd.to_datetime(Future_Features_df_IMB.index)

    IMB_Historical_Features, IMB_Future_Features, MAE_CTB_IMB = Format_Raw_Data(IMB_Features, Future_Features_df_IMB,
                                                                                'IMB Price')
    historical_data_IMB, forecast_data_IMB, Historical_Profits_IMB, Forecast_Profits_IMB = BESS_Strategy(
        IMB_Historical_Features, IMB_Future_Features)
    """
    # APX Predictions
    APX_Features, Future_Features_df_APX = Create_Raw_Input_Date('EU.EL.UK.APX.RPD.FD', 'PRICE', 'APX Price')

    APX_Features.to_csv('APXFeatures.csv')
    Future_Features_df_APX.to_csv('APX_FutFeatures.csv')
    print(APX_Features, Future_Features_df_APX)
    print(APX_Features.columns, Future_Features_df_APX.columns)

    APX_Historical_Features, APX_Future_Features, MAE_CTB_APX = Format_Raw_Data(APX_Features, Future_Features_df_APX,'APX Price')

    historical_data_APX, forecast_data_APX, Historical_Profits_APX, Forecast_Profits_APX = BESS_Strategy(
        APX_Historical_Features, APX_Future_Features)


    # N2EX Predictions
    N2EX_Features, Future_Features_df_N2EX = Create_Raw_Input_Date('EU.EL.GB.N2EX.HH.DA', 'PRICE', 'N2EX Price')

    N2EX_Features.to_csv('N2EXFeatures.csv')
    Future_Features_df_N2EX.to_csv('N2EX_FutFeatures.csv')
    print(N2EX_Features, Future_Features_df_N2EX)
    print(N2EX_Features.columns, Future_Features_df_N2EX.columns)

    N2EX_Historical_Features, N2EX_Future_Features, MAE_CTB_N2EX = Format_Raw_Data(N2EX_Features,Future_Features_df_N2EX,'N2EX Price')

    historical_data_N2EX, forecast_data_N2EX, Historical_Profits_N2EX, Forecast_Profits_N2EX = BESS_Strategy(
        N2EX_Historical_Features, N2EX_Future_Features)

