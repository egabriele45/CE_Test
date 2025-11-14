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

def STARR_Calc_HS(params):
    Portfolio_Weights = params

    sum = 0
    for i in range(0, len(Portfolio_Weights)):
        sum = round(sum + Portfolio_Weights[i],5)

    Sample_Size = len(Raw_Data_1)

    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()

    Portfolio_Returns_Daily = np.zeros(Sample_Size)
    for day in range(0,Sample_Size):
        Portfolio_Returns_Daily[day] = (Raw_Data_2[day] * Portfolio_Weights).sum()

    Portfolio_Return = gmean(1+Portfolio_Returns_Daily)-1

    Confidence_Interval = 0.99

    Percentile = np.arange(0.002, 5.002, 0.002)
    Historical_VaR = np.zeros(len(Percentile))

    for p in range(0,len(Percentile)):
        Historical_VaR[p] = np.percentile(Portfolio_Returns_Daily,Percentile[p])

    Var_df = pd.DataFrame({'Percentile':Percentile,'Historical_VaR':Historical_VaR})
    CVaR_HS = Var_df['Historical_VaR'][Var_df['Percentile'] < (1-Confidence_Interval)].mean()

    Risk_Free_Rate = 0.0157

    Annualised_Expected_Return = ((1+Portfolio_Return)**(252))-1

    STARR_HS_CVaR = (Annualised_Expected_Return - Risk_Free_Rate) / (-CVaR_HS)
    return -STARR_HS_CVaR

def STARR_Calc_IM(params):
    Portfolio_Weights = params

    sum = 0
    for i in range(0, len(Portfolio_Weights)):
        sum = round(sum + Portfolio_Weights[i],5)

    Sample_Size = len(Raw_Data_1)

    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()

    Portfolio_Returns_Daily = np.zeros(Sample_Size)
    for day in range(0,Sample_Size):
        Portfolio_Returns_Daily[day] = (Raw_Data_2[day] * Portfolio_Weights).sum()

    Portfolio_Return = gmean(1+Portfolio_Returns_Daily)-1
    Portfolio_StDev = sts.stdev(Portfolio_Returns_Daily)

    Confidence_Interval = 0.99

    Percentile = np.arange(0.002, 5.002, 0.002)
    Historical_VaR = np.zeros(len(Percentile))

    for p in range(0,len(Percentile)):
        Historical_VaR[p] = np.percentile(Portfolio_Returns_Daily,Percentile[p])

    Risk_Free_Rate = 0.0157

    Annualised_Expected_Return = ((1+Portfolio_Return)**(252))-1

    Z_Stat = ndtri(Confidence_Interval)
    Probability_Density = norm.pdf(Z_Stat)
    Z_Stat_Inverse_Mills = Probability_Density / (1 - Confidence_Interval)
    CVar_IM = Portfolio_Return - (Portfolio_StDev * Z_Stat_Inverse_Mills)

    STARR_IM_CVaR = (Annualised_Expected_Return - Risk_Free_Rate) / (-CVar_IM)
    return -STARR_IM_CVaR

# Maximize STARR Ratio using by HS by changing weights of portfolio
def STARR_MAX_HS(params):
    cons = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})
    res = spop.minimize(STARR_Calc_HS, params, method='SLSQP',
                        bounds=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)), constraints=cons)
    # Weights of each product in portfolio
    params = res.x

    # STARR Ratio using Historical Simulations CVaR
    STARR_HS = -float(res.fun)


    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()

    # Calculate Portfolio Returns using new weights
    Sample_Size = len(Raw_Data_1)
    Portfolio_Returns_Daily = np.zeros(Sample_Size)
    for day in range(0, Sample_Size):
        Portfolio_Returns_Daily[day] = (Raw_Data_2[day] * params).sum()
    Portfolio_Return = gmean(1 + Portfolio_Returns_Daily) - 1
    Annualised_Expected_Return = ((1 + Portfolio_Return) ** (252)) - 1

    # Calculate VaR using Historical Simulations
    Percentile = np.arange(0.002, 5.002, 0.002)
    Historical_VaR = np.zeros(len(Percentile))
    for p in range(0, len(Percentile)):
        Historical_VaR[p] = np.percentile(Portfolio_Returns_Daily, Percentile[p])
    Var_df = pd.DataFrame({'Percentile': Percentile, 'Historical_VaR': Historical_VaR})
    Confidence_Interval = 0.99
    CVaR_HS = Var_df['Historical_VaR'][Var_df['Percentile'] < (1 - Confidence_Interval)].mean()

    print(f'\nHistorical Simulations Method')
    print('Max STARR Ratio (HS) of Portfolio: ' + str(round(STARR_HS, 3)))
    print('Portfolio Average Daily Return: ' + str(round(100*Portfolio_Return, 3)) + '%')
    print('Portfolio Annualised Return: ' + str(round(100*Annualised_Expected_Return, 3)) + '%')
    print('Portfolio Risk: ' + str(round(100*CVaR_HS, 3)) + '%')
    print(f'\nPortfolio Weights:')
    Raw_Data_3 = Raw_Data_1.copy()
    Raw_Data_3.columns = Raw_Data_3.columns.str.replace('Returns ', '')
    for y in range(0, len(Raw_Data_3.columns)):
        print(f'{Raw_Data_3.columns[y]}: {params[y]}')
    return STARR_HS

# Maximize STARR Ratio using by IM by changing weights of portfolio
def STARR_Max_IM(params):
    cons = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})
    res1 = spop.minimize(STARR_Calc_IM, params, method='SLSQP',
                        bounds=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)), constraints=cons)

    # Weights of each product in portfolio
    params = res1.x

    # STARR Ratio using Inverse Mills CVaR
    STARR_IM = -float(res1.fun)

    Raw_Data_2 = Raw_Data_1.copy()
    Raw_Data_2 = Raw_Data_2.to_numpy()

    # Calculate Portfolio Returns using new weights
    Sample_Size = len(Raw_Data_1)
    Portfolio_Returns_Daily = np.zeros(Sample_Size)
    for day in range(0, Sample_Size):
        Portfolio_Returns_Daily[day] = (Raw_Data_2[day] * params).sum()
    Portfolio_Return = gmean(1 + Portfolio_Returns_Daily) - 1
    Portfolio_StDev = sts.stdev(Portfolio_Returns_Daily)
    Annualised_Expected_Return = ((1 + Portfolio_Return) ** (252)) - 1

    # Calculate VaR using Inverse Mills
    Confidence_Interval = 0.99
    Z_Stat = ndtri(Confidence_Interval)
    Probability_Density = norm.pdf(Z_Stat)
    Z_Stat_Inverse_Mills = Probability_Density / (1 - Confidence_Interval)
    CVar_IM = Portfolio_Return - (Portfolio_StDev * Z_Stat_Inverse_Mills)

    print(f'\nInverse Mills Method')
    print('Max STARR Ratio (IM) of Portfolio: ' + str(round(STARR_IM, 3)))
    print('Portfolio Average Daily Return: ' + str(round(100*Portfolio_Return, 3)) + '%')
    print('Portfolio Annualised Return: ' + str(round(100*Annualised_Expected_Return, 3)) + '%')
    print('Portfolio Risk: ' + str(abs(round(100*CVar_IM, 3))) + '%')
    print(f'\nPortfolio Weights:')
    Raw_Data_3 = Raw_Data_1.copy()
    Raw_Data_3.columns = Raw_Data_3.columns.str.replace('Returns ', '')
    for y in range(0, len(Raw_Data_3.columns)):
        print(f'{Raw_Data_3.columns[y]}: {params[y]}')
    return STARR_IM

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
                    'December',2025, "Dec-24 UKA")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('Q.14_ICE_ROTTERDAM_COAL_API2_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'Calendar Year',2025, "API2 Cal25")
    Raw_Data = DF_JOIN(Raw_Data,df)
    df = Zema_Data('O.29_ICE_BRENT_FUTURES.MARKET.QUOTED.CLOSE',"2020-01-01",yesterday,
                    'January',2025, "Jan-25 BRENT")
    Raw_Data = DF_JOIN(Raw_Data,df)
    Raw_Data = Raw_Data.ffill()
    Raw_Data_1 = Returns(Raw_Data)
    STARR_MAX_HS([0.1,0.1,0.1,0.1,0.2,0.2,0.2])
    STARR_Max_IM([0.1,0.1,0.1,0.1,0.2,0.2,0.2])
