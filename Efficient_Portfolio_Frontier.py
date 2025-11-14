import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statistics as sts
from scipy.stats import norm
import datetime
from datetime import datetime as dt
from Zema_API import get_token, get_data, data_extract
from datetime import timedelta
import warnings
from math import prod
import scipy.optimize as spop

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

def Portfolio_Data():
    Raw_Data = pd.DataFrame(columns=["Blank"])
    df = Zema_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE', "2020-01-01", yesterday,
                   'Calendar Year', 2025, "UK Power B Cal25")
    Raw_Data = DF_Concat(Raw_Data, df)

    Zema_Curves = [['PW.141_EEX_FRENCH_POWER_BASELOAD.MARKET.QUOTED.CLOSE','Calendar Year','FR Power B Cal25'],
                   ['NG.106_ICE_TTF_GAS.MARKET.QUOTED.CLOSE','Calendar Year','ICE TTF Cal25'],
                   ['NG.17_ICE_NBP_GAS.MARKET.QUOTED.CLOSE','Calendar Year','ICE NBP Cal25'],
                   ['TC.232_UKA_Emmisions_Trader_Inputs','December','Dec-25 UKA'],
                   ['Q.14_ICE_ROTTERDAM_COAL_API2_FUTURES.MARKET.QUOTED.CLOSE','Calendar Year',"API2 Cal25"],
                   ['O.29_ICE_BRENT_FUTURES.MARKET.QUOTED.CLOSE','January','Jan-25 BRENT']]

    for slice1 in range(len(Zema_Curves)):
        df = Zema_Data(Zema_Curves[slice1][0], "2020-01-01", yesterday,
                       Zema_Curves[slice1][1], 2025, Zema_Curves[slice1][2])
        Raw_Data = DF_JOIN(Raw_Data, df)

    Raw_Data = Raw_Data.ffill()
    Raw_Data = pd.DataFrame(Raw_Data)
    Raw_Data_1 = Returns(Raw_Data)
    return Raw_Data, Raw_Data_1

# Efficient Portfolio Frontier to calculate min risk, max return and target return portfolio
def Efficient_Portolio_frontier(data, Target_Return):
    Raw_Data_2 = data.copy()
    Raw_Data_2.columns = Raw_Data_2.columns.str.replace('Returns ', '')

    # Risk and Returns of starting portfolio
    Return_Matrix = (np.prod(1 + Raw_Data_2) ** (1 / Number_of_years)) - 1
    Risk_Matrix = np.std(Raw_Data_2) * np.sqrt(252)

    # Covariance and Inverse matrices of portfolio returns
    Covariance_Matrix = Raw_Data_2.cov() * 252
    Inverse_Cov_Matrix = np.linalg.inv(Covariance_Matrix)

    # Variables
    e_matrix = np.ones(len(Raw_Data_2.columns))
    h_matrix = np.matmul(e_matrix, Inverse_Cov_Matrix)
    g_matrix = np.matmul(Return_Matrix, Inverse_Cov_Matrix)

    alpha = np.matmul(e_matrix, np.transpose(h_matrix))
    beta = np.matmul(e_matrix, np.transpose(g_matrix))
    gamma = np.matmul(Return_Matrix, np.transpose(g_matrix))
    delta = (alpha * gamma) - (beta ** 2)

    # Minimum Variance Portfolio, i.e minimum risk portfolio
    MVP_Matrix = h_matrix / alpha
    MVP_Return = (MVP_Matrix * Return_Matrix).sum()
    MVP_Risk = np.sqrt(np.matmul(MVP_Matrix, np.matmul(Covariance_Matrix, np.transpose(MVP_Matrix))))

    # Tangency Portfolio, i.e maximum risk portfolio
    TANG_Matrix = g_matrix / beta
    TANG_Return = (TANG_Matrix * Return_Matrix).sum()
    TANG_Risk = np.sqrt(np.matmul(TANG_Matrix, np.matmul(Covariance_Matrix, np.transpose(TANG_Matrix))))

    # Calculate Portfolio Frontier Risk and Return levels
    Return_axis = np.arange(-2, 2.001, 0.001)
    Risk_axis = np.zeros(len(Return_axis))
    for x in range(len(Risk_axis)):
        Risk_axis[x] = np.sqrt(((alpha * Return_axis[x] ** 2) - (2 * beta * Return_axis[x]) + gamma) / delta)

    Lambda = (gamma - (beta * Target_Return)) / delta
    Mu = ((alpha * Target_Return) - beta) / delta


    # Get Return, Risk and Weights for Target Portfolio
    Weights_for_target = (Lambda * h_matrix) + (Mu * g_matrix)
    Portfolio_Return_T = (Weights_for_target * Return_Matrix).sum()
    Portfolio_Risk_T = np.sqrt(
        np.matmul(Weights_for_target, np.matmul(Covariance_Matrix, np.transpose(Weights_for_target))))

    # Print Output Matrices, Returns and Risk
    print('Efficient Portfolio Frontier for a Commodities Portfolio:')

    print(f"\nMinimum Variance Portfolio:\nReturns: " + str(round(100 * MVP_Return, 2)) + f"%\nRisk: " + str(
        round(100 * MVP_Risk, 2)) + f"%\n\nWeights:")
    for y in range(len(Raw_Data_2.columns)):
        print(Raw_Data_2.columns[y] + ': ' + str(round(100 * MVP_Matrix[y], 2)) + "%")

    print(f"\nMax Return (Tangent) Portfolio \nReturns: " + str(round(100 * TANG_Return, 2)) + f"%\nRisk: " + str(
        round(100 * TANG_Risk, 2)) + f"%\n\nWeights:")
    for z in range(len(Raw_Data_2.columns)):
        print(Raw_Data_2.columns[z] + ': ' + str(round(100 * TANG_Matrix[z], 2)) + "%")

    print(f"\n" + str(round(100 * Target_Return, 2)) + "% Target Return Portfolio: " + f"\nReturns: " + str(
        round(100 * Portfolio_Return_T, 2)) + f"%\nRisk: " + str(round(100 * Portfolio_Risk_T, 2)) + f"%\n\nWeights:")
    for a in range(len(Raw_Data_2.columns)):
        print(Raw_Data_2.columns[a] + ': ' + str(round(100 * Weights_for_target[a])) + "%")

    # Line plot Efficient Portfolio Frontier and Scatter Plot MVP, Tangent Portfolio, Target Return Portflio
    f, ax = plt.subplots(1, 1, figsize=(12, 8))

    ax.plot(100 * Risk_axis, 100 * Return_axis, color="blue", label='Portfolio Frontier',
            linestyle="solid")
    ax.scatter(100 * MVP_Risk, 100 * MVP_Return, color="yellow", label='MVP',
               marker="o")
    ax.scatter(100 * TANG_Risk, 100 * TANG_Return, color="black", label='TAN Portfolio',
               marker="o")
    ax.scatter(100 * Portfolio_Risk_T, 100 * Portfolio_Return_T, color="green", label='Target Portfolio',
               marker="o")
    for product in range(0, len(Raw_Data_2.columns)):
        ax.plot(100 * Risk_Matrix[product], 100 * Return_Matrix[product], color=np.random.rand(3, ),
                label=Raw_Data_2.columns[product],
                marker="o")

    custom_xlim = (
    min(min(100 * Risk_axis), 100 * MVP_Risk, 100 * TANG_Risk, 100 * Portfolio_Risk_T, min(100 * Risk_Matrix)) - 5,
    max(max(100 * Risk_axis), 100 * MVP_Risk, 100 * TANG_Risk, 100 * Portfolio_Risk_T, max(100 * Risk_Matrix)) + 5)
    plt.setp(ax, xlim=custom_xlim)

    ax.set_xlabel('Risk (%)', fontsize=14)
    ax.set_ylabel('Return (%)', fontsize=14)
    ax.set_title('Efficient Portfolio Frontier', fontsize=15)

    ax.tick_params(axis='both', labelsize=13)
    ax.legend(fontsize=12, loc="upper right")
    plt.gcf().autofmt_xdate(rotation=0, ha='center')
    plt.show()

if __name__ == '__main__':
    jsonOutput = get_token()
    Raw_Data, Raw_Data_1 = Portfolio_Data()
    Number_of_years = len(Raw_Data_1)/252
    Efficient_Portolio_frontier(Raw_Data_1,0.15)




