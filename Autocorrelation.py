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


warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore")
yesterday = (datetime.datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
year_plus_one = ((dt.now().year)+1)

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

# Returns Durbin-Watson Autocorrelation Statistic
def Autocorrelation(Zema_Curve1, contract_type1, contract_period1, column_rename1, Zema_Curve2, contract_type2,
                    contract_period2, column_rename2):

    # Create blank new dataframe
    Raw_Data = pd.DataFrame(columns=["Blank"])

    # Get Zema Data
    df = Zema_Data(Zema_Curve1, "2020-01-01", yesterday, contract_type1, contract_period1, column_rename1)
    Raw_Data = DF_Concat(Raw_Data, df)
    df = Zema_Data(Zema_Curve2, "2020-01-01", yesterday, contract_type2, contract_period2, column_rename2)
    Raw_Data = DF_JOIN(Raw_Data, df)
    Raw_Data = Raw_Data.ffill()
    Raw_Data_1 = Returns(Raw_Data)
    Raw_Data_2 = Raw_Data_1.copy()

    # Calculate Durbin-Watson Variables
    coefficients = np.polyfit(Raw_Data_2[Raw_Data_2.columns[0]], Raw_Data_2[Raw_Data_2.columns[1]], 1)
    slope, intercept = coefficients
    Raw_Data_2['Expected Returns'] = slope * Raw_Data_2[Raw_Data_2.columns[1]] + intercept
    Raw_Data_2['Residuals'] = Raw_Data_2['Expected Returns'] - Raw_Data_2[Raw_Data_2.columns[0]]
    Raw_Data_2['Squared Difference'] = (Raw_Data_2['Residuals'] - Raw_Data_2['Residuals'].shift(1)) ** 2
    DB_Sum_Squared = Raw_Data_2['Squared Difference'].sum()
    DB_Sum_Squared_Residual = sum(i * i for i in Raw_Data_2['Residuals'])
    Durbin_Watson_Autocorrelation = DB_Sum_Squared / DB_Sum_Squared_Residual

    # Print final stat and explanation
    if 0 < Durbin_Watson_Autocorrelation < 1:
        print('There is strong Positive AutoCorrelation between assets. DB: ' + str(
            round(Durbin_Watson_Autocorrelation, 2)))
    elif 1 < Durbin_Watson_Autocorrelation < 2:
        print('There is marginal Positive AutoCorrelation between assets. DB: ' + str(
            round(Durbin_Watson_Autocorrelation, 2)))
    elif 2 < Durbin_Watson_Autocorrelation < 3:
        print('There is marginal Negative AutoCorrelation between assets. DB: ' + str(
            round(Durbin_Watson_Autocorrelation, 2)))
    elif 3 < Durbin_Watson_Autocorrelation < 4:
        print('There is strong Negative AutoCorrelation between assets. DB: ' + str(
            round(Durbin_Watson_Autocorrelation, 2)))

    return Durbin_Watson_Autocorrelation

if __name__ == '__main__':

    jsonOutput = get_token()
    Autocorrelation('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE','Calendar Year',2025, 'UK Power B Cal25',
                    'PW.141_EEX_FRENCH_POWER_BASELOAD.MARKET.QUOTED.CLOSE','Calendar Year',2025, 'FR Power B Cal25')
    