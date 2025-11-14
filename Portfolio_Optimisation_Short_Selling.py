import numpy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statistics as sts
from scipy.stats import norm
import seaborn as sns
from random import random
import datetime
from datetime import datetime as dt
from Zema_API import get_token, get_data, data_extract
from datetime import timedelta
import warnings
from math import prod
import scipy.optimize as spop
from scipy.special import ndtri
from scipy.stats import gmean

import cvxpy as cp
import pulp


warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore")
yesterday = (datetime.datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
year_plus_one = ((dt.now().year)+1)

Raw_Data = pd.DataFrame(columns=["Blank"])

def Zema_Data(Zema_Curve_Name,start_date,end_date,contract,year, column_rename):
    global df_response
    response = get_data(jsonOutput, Zema_Curve_Name, start_date, end_date)
    df_response = data_extract(response)
    df_response = df_response.rename(columns={'oprDate': 'Date', 'value': column_rename, 'contractYear': 'Year'})
    df_response = df_response[df_response['contractName']==contract]
    df_response = df_response[df_response['Year'] == year]
    df_response['Date'] = pd.to_datetime(df_response['Date'])
    df_response = df_response.drop(columns=['contractStart', 'contractEnd', 'contractName', 'contractMonth', 'type', 'name', 'updatedBy','Year'])
    df_response['Date'] = pd.to_datetime(df_response['Date'])
    df_response.index = pd.to_datetime(df_response['Date'])
    df_response = df_response.drop(columns=['Date'])
    return df_response


def DF_Concat(Raw_Data,df):
    Raw_Data = pd.concat([Raw_Data,df])
    try:
        Raw_Data = Raw_Data.drop(columns=['Blank'])
    except:
        ""
    return Raw_Data

def DF_JOIN(Raw_Data,df):
    Raw_Data = Raw_Data.join(df, how="left", on=Raw_Data.index)
    try:
        Raw_Data = Raw_Data.drop(columns=['key_0'])
    except:
        ""
    return Raw_Data

def Data_Cleanup(data):
    data.index = pd.to_datetime(data['Date'])
    for not_needed in ('Unnamed: 0','Date'):
        try:
            data = data.drop(columns=[not_needed])
        except:
            ""
    return data

def Returns(Raw_Data):
    # Calculate returns
    for x in range(0, len(Raw_Data.columns)):
        Raw_Data["Returns " + str(Raw_Data.columns[x])] = (Raw_Data[Raw_Data.columns[x]] / Raw_Data[Raw_Data.columns[x]].shift(1)) - 1
    Raw_Data_1 = Raw_Data.copy()
    Raw_Data_1 = Raw_Data_1.iloc[1:]
    Raw_Data_1[list(Raw_Data_1.filter(regex='Returns'))] = Raw_Data_1[list(Raw_Data_1.filter(regex='Returns'))].astype(
        float)
    Raw_Data_1 = Raw_Data_1[list(Raw_Data_1.filter(regex='Returns'))]
    Raw_Data_1 = pd.DataFrame(Raw_Data_1)
    return Raw_Data_1

def Portfolio_Return(params):
    # Step 1: Calculate daily returns
    returns_df = Raw_Data.copy()

    for col in Raw_Data.columns:
        returns_df[f"Returns {col}"] = Raw_Data[col].pct_change()

    # Step 2: Clean up and isolate return columns
    returns_df = returns_df.dropna()
    return_columns = [col for col in returns_df.columns if "Returns" in col]
    returns_only = returns_df[return_columns]

    # Step 3: Calculate mean returns and annualize
    mean_returns = returns_only.mean() * 252  # Annualized

    # Step 4: Compute portfolio return
    portfolio_return = np.dot(params, mean_returns.values)
    return portfolio_return

def Risk_Calc(params):
    number_of_years = len(Raw_Data_1)/252
    Return_Matrix = np.zeros(len(Raw_Data_1.columns))
    Risk_Matrix = np.zeros(len(Raw_Data_1.columns))

    for product in range(len(Return_Matrix)):
        Return_Matrix[product] = ((Raw_Data[Raw_Data.columns[product]].iloc[0])/(Raw_Data[Raw_Data.columns[product]].iloc[len(Raw_Data)-1]))**(1/number_of_years)-1
        Risk_Matrix[product] = sts.stdev(Raw_Data_1[Raw_Data_1.columns[product]])*np.sqrt(252)

    Return_df = pd.DataFrame(Raw_Data_1)
    Return_Covariance_Matrix = (Return_df.cov()) * 252

    Portfolio_Risk = np.sqrt(np.matmul(np.matmul(params,Return_Covariance_Matrix),(np.transpose(params))))
    return Portfolio_Risk

def Risk_Min(params):
    # Minimise Risk
    cons = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})
    res = spop.minimize(Risk_Calc, params, method='Nelder-Mead',
                        bounds=((0, 1), (0, 1), (0, 1)), constraints=cons, options={'disp':False})
    params = res.x
    Min_Risk = float(res.fun)

    number_of_years = len(Raw_Data_1) / 252
    Return_df = pd.DataFrame(Raw_Data_1)
    Return_Matrix = np.zeros(len(Raw_Data_1.columns))

    for product in range(len(Return_Matrix)):
        Return_Matrix[product] = ((Raw_Data[Raw_Data.columns[product]].iloc[0]) / (
        Raw_Data[Raw_Data.columns[product]].iloc[len(Raw_Data) - 1])) ** (1 / number_of_years) - 1

    Portfolio_Return = (params * Return_Matrix).sum()
    Theta = 2
    Utility = Portfolio_Return - (Theta/2 * (Min_Risk**2))

    Return_Covariance_Matrix = (Return_df.cov()) * 252
    Portfolio_Risk = np.sqrt(np.matmul(np.matmul(params, Return_Covariance_Matrix), (np.transpose(params))))

    if abs(Portfolio_Risk) > abs(Min_Risk):
        Utility = 0

    short_positions = params[params < 0]
    Short_Interest = np.sum(short_positions)
    Margin = 0.5
    Cash = Short_Interest * Margin

    if np.sum(params) + Cash != 1:
        Utility = 0

    return -Utility

def Utility_Max(params):
    cons = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})
    res = spop.minimize(Risk_Min, params, method='Nelder-Mead',
                        bounds=((0, 1), (0, 1), (0, 1)), constraints=cons, options={'disp':False})

    params = res.x
    Max_Utility = -float(res.fun)

    number_of_years = len(Raw_Data_1) / 252
    Return_Matrix = np.zeros(len(Raw_Data_1.columns))
    Return_df = pd.DataFrame(Raw_Data_1)

    for product in range(len(Return_Matrix)):
        Return_Matrix[product] = ((Raw_Data[Raw_Data.columns[product]].iloc[0]) / (
        Raw_Data[Raw_Data.columns[product]].iloc[len(Raw_Data) - 1])) ** (1 / number_of_years) - 1

    Portfolio_Return = (params * Return_Matrix).sum()

    Return_Covariance_Matrix = (Return_df.cov()) * 252
    Portfolio_Risk = np.sqrt(np.matmul(np.matmul(params, Return_Covariance_Matrix), (np.transpose(params))))

    short_positions = params[params < 0]
    Short_Interest = np.sum(short_positions)
    Margin = 0.5
    Cash = Short_Interest * Margin

    print(f"Portfolio Returns: {round(Portfolio_Return,2)}")
    print(f"Portfolio Risk: {round(Portfolio_Risk,2)}")
    print(f"Max Utility: {round(Max_Utility)}")
    print(f"Cash: {Cash}")

# === Step 1: Calculate expected returns and covariance matrix ===
def prepare_data(Raw_Data):
    Raw_Data_1 = Returns(Raw_Data)
    mu = Raw_Data_1.mean() * 252  # Annualized expected returns
    Sigma = Raw_Data_1.cov() * 252  # Annualized covariance matrix
    return mu.values, Sigma.values

# === Step 2: Define utility maximization problem ===
def optimize_portfolio(mu, Sigma, theta, solver_t):
    n = len(mu)
    w = cp.Variable(n)

    # Utility function: maximize (mu^T w - (theta/2) * w^T Σ w)
    utility = mu @ w - (theta / 2) * cp.quad_form(w, Sigma)
    objective = cp.Maximize(utility)

    # Constraints: weights sum to 1, no shorting
    constraints = [cp.sum(w) == 1, w >= 0, w <= 1]

    # Solve
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=solver_t)

    return w.value, prob.value

def Max_Utility(data, solver_type):

    data_copy = data.copy()

    mu, Sigma = prepare_data(data_copy)

    weights, utility = optimize_portfolio(mu, Sigma, 2, solver_type)

    Port_Returns = Portfolio_Return(weights)
    Port_Risk = Risk_Calc(weights)

    print("\n")
    print(f"{solver_type} Weights: {weights}")
    print(f"{solver_type} Utility: {utility}")
    print(f"{solver_type} Portfolio Returns: {Port_Returns}")
    print(f"{solver_type} Portfolio Risk: {Port_Risk}")

    return weights, utility, Port_Returns, Port_Risk

# Maximize returns using pulp within risk threshold
def Max_Returns_LP_Coinor(data, risk_threshold):
    data_copy = data.copy()
    mu, Sigma = prepare_data(data_copy)

    # Calculate annualized volatility from covariance matrix
    vol = np.sqrt(np.diag(Sigma))  # standard deviation = sqrt of variance

    n = len(mu)
    model = pulp.LpProblem("Maximize_Return_With_Volatility_Constraint", pulp.LpMaximize)

    # Define weight variables
    weights = [pulp.LpVariable(f'w_{i}', lowBound=0, upBound=1) for i in range(n)]

    # Objective: maximize expected return
    model += pulp.lpSum([mu[i] * weights[i] for i in range(n)])

    # Constraint: weights sum to 1
    model += pulp.lpSum(weights) == 1

    # Constraint: weighted average volatility <= threshold
    model += pulp.lpSum([vol[i] * weights[i] for i in range(n)]) <= risk_threshold

    # Solve using COIN-OR
    #model.solve(pulp.PULP_CBC_CMD(msg=False))

    model.solve(pulp.COIN_CMD(msg=False))

    # Return optimal weights
    optimal_weights =[w.varValue for w in weights]

    portfolio_return = np.dot(optimal_weights, mu)
    portfolio_volatility = np.dot(optimal_weights, vol)

    # Print results
    print("Optimal weights:", optimal_weights)
    print(f"Expected Portfolio Return: {round(portfolio_return, 4)}")
    print(f"Weighted Average Volatility: {round(portfolio_volatility, 4)}")

    return optimal_weights


if __name__ == '__main__':


    jsonOutput = get_token()
    df = Zema_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2026, "UK Power B Cal26")
    Raw_Data = DF_Concat(Raw_Data,df)
    df = Zema_Data('PW.141_EEX_FRENCH_POWER_BASELOAD.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2026, "FR Power B Cal26")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('NG.106_ICE_TTF_GAS.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2026, "ICE TTF Cal26")
    Raw_Data = DF_JOIN(Raw_Data, df)
    df = Zema_Data('NG.17_ICE_NBP_GAS.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2026, "ICE NBP Cal26") 
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('TC.232_UKA_Emmisions_Trader_Inputs',"2020-01-01",yesterday,
                    'December',2025, "Dec-25 UKA")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('Q.14_ICE_ROTTERDAM_COAL_API2_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2026, "API2 Cal26")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('O.29_ICE_BRENT_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'January',2026, "Jan-26 BRENT")
    Raw_Data = DF_JOIN(Raw_Data,df)

    Raw_Data = Raw_Data.ffill()
    Raw_Data = pd.DataFrame(Raw_Data)
    
    Raw_Data_1 = Returns(Raw_Data)


    Raw_Data.to_csv('Raw_Data.csv')
    Raw_Data_1.to_csv('Raw_Data1.csv')



    """
    Raw_Data = pd.read_csv('Raw_Data.csv')
    Raw_Data_1 = pd.read_csv('Raw_Data1.csv')

    Raw_Data = Raw_Data.set_index('Unnamed: 0')
    Raw_Data.index = pd.to_datetime(Raw_Data.index)

    Raw_Data_1 = Raw_Data_1.set_index('Unnamed: 0')
    Raw_Data_1.index = pd.to_datetime(Raw_Data_1.index)

    print(Raw_Data)
    print(Raw_Data_1)

    #Max_Utility(Raw_Data,"HIGHS")
    #Max_Utility(Raw_Data, "CPLEX")

    #Max_Returns_LP_Coinor(Raw_Data,0.5)
    """







    #params = [0.3,0.3,0.4]
    #Utility_Max(params)






