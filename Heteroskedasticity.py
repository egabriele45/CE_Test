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
from scipy.stats import t
from sklearn.linear_model import LinearRegression
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms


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

def quantile_exc(ser, q):
    ser_sorted = ser.sort_values()
    rank = q * (len(ser) + 1) - 1
    assert rank > 0, 'quantile is too small'
    rank_l = int(rank)
    return ser_sorted.iat[rank_l] + (ser_sorted.iat[rank_l + 1] -
                                     ser_sorted.iat[rank_l]) * (rank - rank_l)


# Breusch-Pagan test for Heteroscedasticity
# Yest whether variance of regression depends on independent variables, it it varies then heteroscedastic
def Heteroskedasticity_BP(Zema_Curve_1, contract1, period1, column_rename1, Zema_Curve_2, contract2, period2,
                          column_rename2, Zema_Curve_3, contract3, period3, column_rename3, Confidence_Level):

    Raw_Data = pd.DataFrame(columns=["Blank"])
    df = Zema_Data(Zema_Curve_1, "2020-01-01", yesterday, contract1, period1, column_rename1)
    Raw_Data = DF_Concat(Raw_Data, df)
    df = Zema_Data(Zema_Curve_2, "2020-01-01", yesterday, contract2, period2, column_rename2)
    Raw_Data = DF_JOIN(Raw_Data, df)
    df = Zema_Data(Zema_Curve_3, "2020-01-01", yesterday, contract3, period3, column_rename3)
    Raw_Data = DF_JOIN(Raw_Data, df)
    Raw_Data = Raw_Data.ffill()

    formula_smf = f'{Raw_Data.columns[0]} ~ {Raw_Data.columns[1]}+{Raw_Data.columns[2]}'

    fit = smf.ols(formula=formula_smf, data=Raw_Data).fit()

    # Able to print summary of data
    # print(fit.summary())

    names = ['Lagrange multiplier statistic', 'p-value',
             'f-value', 'f p-value']

    # Get the test result
    test_result = sms.het_breuschpagan(fit.resid, fit.model.exog)

    # Create a zipped list of outputs from test
    Test_Output = list(zip(names, test_result))

    # p Value signifies probabilty of not having htsctkdy
    # f value is calculated as ratio of variance between groups, signifies whether there is a significant htsctdy. Large f value signifies models fit improves.
    # f value is to understnad impact of variabls on model, while p value determines whether impact is statistically significant
    # p value focuses on individual coefficient, whilst fp focuses on joint significants of all variables
    Lagrange = Test_Output[0][1]
    p_value = Test_Output[1][1]
    f_value = Test_Output[2][1]
    fp_value = Test_Output[3][1]

    if p_value < Confidence_Level:
        print(
            f'Test Results:\nWith a p Value of {p_value} there is sufficient evidence to say that Heteroscedastiicty is present in the data.')
    else:
        print(
            f'With a p Value of {p_value} there is insufficient evidence to say that Heteroscedastiicty is present in the data.')

    print(f'\nTest Statistics:\nLangrange Multiplier:{Lagrange}\nf Value:{f_value}\nf p Value:{fp_value}')
    return Lagrange, p_value, f_value, fp_value

if __name__ == '__main__':

    jsonOutput = get_token()
    Heteroskedasticity_BP('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE','Calendar Year', 2025, "UK_Power_B_Cal25",
                          'NG.17_ICE_NBP_GAS.MARKET.QUOTED.CLOSE','Calendar Year', 2025, "ICE_NBP_Cal25",
                          'TC.232_UKA_Emmisions_Trader_Inputs', 'December', 2025, "Dec_24_UKA",0.05)





