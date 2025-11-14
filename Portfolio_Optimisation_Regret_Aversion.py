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

# Regret Aversion returning Portfolio Returns
def Aversion_Calc_Returns(params1):
    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()
    Sample_Size = len(Raw_Data_2)

    Best_Return = np.zeros(Sample_Size)

    for i in range(Sample_Size):
        Best_Return[i] = max(Raw_Data_2[i])

    number_of_years = len(Raw_Data_2) / 252

    Portfolio_Returns = np.zeros(len(Raw_Data_1.columns))

    for x in range(len(Portfolio_Returns)):
        Portfolio_Returns[x] = ((Raw_Data[Raw_Data.columns[x]].iloc[0]) / (
        Raw_Data[Raw_Data.columns[x]].iloc[len(Raw_Data) - 1])) ** (1 / number_of_years) - 1

    Portfolio_Return = (params1 * Portfolio_Returns).sum()
    return -Portfolio_Return

#Regret Aversion
def Aversion_Calc_Regret(params2):
    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()
    Sample_Size = len(Raw_Data_2)

    Best_Return = np.zeros(Sample_Size)
    Regret = np.zeros((Sample_Size,len(Raw_Data_1.columns)))

    for i in range(Sample_Size):
        Best_Return[i] = max(Raw_Data_2[i])
        for x in range(len(Raw_Data_1.columns)):
            Regret[i][x] = Raw_Data_2[i][x] - Best_Return[i]

    Regret_df = pd.DataFrame(Regret)
    number_of_years = len(Raw_Data_2)/252

    Portfolio_Returns = np.zeros(len(Raw_Data_1.columns))
    Portfolio_Risk = np.zeros(len(Raw_Data_1.columns))
    Portfolio_Regret = np.zeros(len(Raw_Data_1.columns))

    for x in range(len(Portfolio_Returns)):
        Portfolio_Returns[x] =((Raw_Data[Raw_Data.columns[x]].iloc[0])/(Raw_Data[Raw_Data.columns[x]].iloc[len(Raw_Data)-1]))**(1/number_of_years)-1
        Portfolio_Risk[x] = sts.stdev(Raw_Data_1[Raw_Data_1.columns[x]])*np.sqrt(252)
        Portfolio_Regret[x] = sts.stdev(Regret_df[Regret_df.columns[x]])*np.sqrt(252)

    Regret_Covariance_Matrx = (Regret_df.cov())*252

    Portfolio_Return = (params2 * Portfolio_Returns).sum()

    Portfolio_Regret = np.sqrt(np.matmul((np.matmul(params2,Regret_Covariance_Matrx.to_numpy())),(np.transpose(params2))))

    target_return = 0.01
    if float(Portfolio_Return) < float(target_return):
        # Penalize the Portfolio_Regret to discourage negative returns
        Portfolio_Regret = Portfolio_Regret + 10000
    return Portfolio_Regret

# SLSQP
def Aversion_Min_V2(params,method1):

    # Maximise Returns
    cons = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})
    res_returns = spop.minimize(Aversion_Calc_Returns, params, method=method1,
                        bounds=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)), constraints=cons)

    params_returns = res_returns.x
    Max_Return = -float(res_returns.fun)
    print(f'\nMinimum Regret Aversion for Target Returns')
    print(f'Max Return using {method1}: ' + str(round(Max_Return*100,2)) + "%")

    # With Max Returns, now minimise regret and lose returns as long as they are above target return
    res_regret = spop.minimize(Aversion_Calc_Regret, params_returns, method=method1,
                        bounds=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)), constraints=cons)

    params_regret = res_regret.x
    # STARR Ratio using Inverse Mills CVaR
    Regret_Aversion = float(res_regret.fun)

    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()
    Sample_Size = len(Raw_Data_2)

    Best_Return = np.zeros(Sample_Size)
    Regret = np.zeros((Sample_Size, len(Raw_Data_1.columns)))

    for i in range(Sample_Size):
        Best_Return[i] = max(Raw_Data_2[i])
        for x in range(len(Raw_Data_1.columns)):
            Regret[i][x] = Raw_Data_2[i][x] - Best_Return[i]

    Regret_df = pd.DataFrame(Regret)
    number_of_years = len(Raw_Data_2) / 252

    Portfolio_Returns = np.zeros(len(Raw_Data_1.columns))
    Portfolio_Risk = np.zeros(len(Raw_Data_1.columns))
    Portfolio_Regret = np.zeros(len(Raw_Data_1.columns))

    for x in range(len(Portfolio_Returns)):
        Portfolio_Returns[x] = ((Raw_Data[Raw_Data.columns[x]].iloc[0]) / (
        Raw_Data[Raw_Data.columns[x]].iloc[len(Raw_Data) - 1])) ** (1 / number_of_years) - 1
        Portfolio_Risk[x] = sts.stdev(Raw_Data_1[Raw_Data_1.columns[x]]) * np.sqrt(252)
        Portfolio_Regret[x] = sts.stdev(Regret_df[Regret_df.columns[x]]) * np.sqrt(252)

    Portfolio_Return = (params_regret * Portfolio_Returns).sum()
    P_Risk = (params_regret * Portfolio_Risk).sum()

    print(f'\nMinimum Regret Portfolio using {method1}:')
    Raw_Data_3 = Raw_Data_1.copy()
    Raw_Data_3.columns = Raw_Data_3.columns.str.replace('Returns ', '')
    for y in range(0, len(Raw_Data_3.columns)):
        print(f'{Raw_Data_3.columns[y]}: {params_regret[y]}')
    print(f'\nRegret Aversion: ' + str(round(Regret_Aversion * 100, 5)) + '%')
    print(f'Portfolio Return: ' + str(round(Portfolio_Return * 100, 5)) + '%')
    print(f'Portfolio Risk: ' + str(round(P_Risk * 100, 5)) + '%')

if __name__ == '__main__':

    jsonOutput = get_token()
    df = Zema_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "UK Power B Cal25")
    Raw_Data = DF_Concat(Raw_Data,df)
    df = Zema_Data('PW.141_EEX_FRENCH_POWER_BASELOAD.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "FR Power B Cal25")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('NG.106_ICE_TTF_GAS.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "ICE TTF Cal25")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('NG.17_ICE_NBP_GAS.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "ICE NBP Cal25")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('TC.232_UKA_Emmisions_Trader_Inputs',"2020-01-01",yesterday,
                    'December',2025, "Dec-25 UKA")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('Q.14_ICE_ROTTERDAM_COAL_API2_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "API2 Cal25")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('O.29_ICE_BRENT_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'January',2025, "Jan-25 BRENT")
    Raw_Data = DF_JOIN(Raw_Data,df)
    Raw_Data = Raw_Data.ffill()
    Raw_Data = pd.DataFrame(Raw_Data)
    Raw_Data_1 = Returns(Raw_Data)
    M = ['SLSQP','trust-constr']
    for methods in M:
        Aversion_Min_V2([0.1,0.1,0.1,0.1,0.1,0.1,0.4],methods)










