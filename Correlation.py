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

def Correlation(Raw_Data_1):
    Raw_Data_Ranked = Raw_Data_1.copy()
    Raw_Data_Ranked = Raw_Data_Ranked.sort_values(by=Raw_Data_Ranked.columns[0])
    Raw_Data_Ranked['Percentile'] = Raw_Data_Ranked[Raw_Data_Ranked.columns[0]].rank(axis=0,pct=True)
    Raw_Data_Corr_Input = Raw_Data_Ranked[list(Raw_Data_Ranked.filter(regex='Returns'))]
    Correlation = Raw_Data_Corr_Input.corr()

    Cond_Corr_1 = np.array([0,0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99],dtype=float)
    Cond_Corr_2 = np.array([0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1],dtype=float)

    Correlation_Matrix = pd.DataFrame({'Cond_Perc_1':Cond_Corr_1,'Cond_Perc_2':Cond_Corr_2})

    Correlation_Matrix = Correlation_Matrix.astype(float)
    Raw_Data_Ranked = Raw_Data_Ranked.astype(float)

    for name in range(0, len(Raw_Data_Ranked.columns)-1):
        corr1 = []
        for x in range(0,len(Cond_Corr_2)):
            Corr = (Raw_Data_Ranked[Raw_Data_Ranked.columns[0]][(Raw_Data_Ranked['Percentile']>Cond_Corr_1[x]) & (Raw_Data_Ranked['Percentile']<Cond_Corr_2[x])].
                    corr(Raw_Data_Ranked[Raw_Data_Ranked.columns[name]][(Raw_Data_Ranked['Percentile']>Cond_Corr_1[x]) & (Raw_Data_Ranked['Percentile']<Cond_Corr_2[x])]))
            corr1.append(Corr)
        corr1 = pd.Series(corr1)
        Correlation_Matrix = Correlation_Matrix.merge(corr1.rename(Raw_Data.columns[name]), left_index=True, right_index=True)
    Correlation_Matrix=Correlation_Matrix.fillna('N/A')
    print('Correlation Matrx by Percentiled Returns:')
    print(Correlation_Matrix)
    return Correlation_Matrix

# Correlation of products using Monte Carlo Method
def Monte_Carlo_Correlation(Dataset,column1,column2,column3):
    Raw_Data_1 = Dataset
    Raw_Data_1 = Raw_Data_1[[column1,column2,column3]]
    Raw_Data_1.columns = Raw_Data_1.columns.str.replace('Returns ','')

    Uncorrelated_Z = pd.DataFrame(columns=[Raw_Data_1.columns[0],Raw_Data_1.columns[1],Raw_Data_1.columns[2]])
    for column in range(0,len(Uncorrelated_Z.columns)):
        Uncorrelated_Z[Uncorrelated_Z.columns[column]] = norm.ppf(np.random.rand(len(Raw_Data_1)), loc=0, scale=1)

    Correlation_matrix = Raw_Data_1.corr()
    Cholesky_Decomposition_matrix = np.linalg.cholesky(Correlation_matrix)
    Correlated_Z = np.transpose(np.matmul(Cholesky_Decomposition_matrix,(np.transpose(Uncorrelated_Z))))

    for col in range(0,len(Raw_Data_1.columns)):
        Average = sts.mean(Raw_Data_1[Raw_Data_1.columns[col]])
        SD = sts.stdev(Raw_Data_1[Raw_Data_1.columns[col]])
        Correlated_Z[Raw_Data_1.columns[col]] = (Correlated_Z[Correlated_Z.columns[col]] * SD) + Average

    Correlated_Matrix_Input = Correlated_Z.copy()
    Correlated_Matrix_Input = Correlated_Matrix_Input.iloc[:, -3:]
    Simulated_Correlation_Matrix = Correlated_Matrix_Input.corr()
    print("Monte-Carlo Method for estimating Correlation of Assets:")
    print("Correlation Matrix:")
    print(Correlation_matrix)
    print(f"\nMonte-Carlo Simulated Correlation Matrix:")
    print(Simulated_Correlation_Matrix)
    return Correlation_matrix, Simulated_Correlation_Matrix

#Quantile Regression Calculation that returns Total Loss
def MC_Corr(params):
    Coefficient_Array = params
    Raw_Data_2 = Raw_Data_1[['Returns ICE TTF Cal25','Returns Dec-24 UKA', 'Returns Jan-25 BRENT']]
    Raw_Data_2.columns = Raw_Data_2.columns.str.replace('Returns ','')
    Raw_Data_2['Constant'] = 1
    Raw_Data_2 = Raw_Data_2.iloc[:,[0,3,1,2]]

    Quantile = 0.5

    Forecast = np.zeros(len(Raw_Data_2))
    Error = np.zeros(len(Raw_Data_2))
    Loss = np.zeros(len(Raw_Data_2))

    test = (Raw_Data_2.iloc[:,[1,2,3]]).to_numpy()
    for x in range(0,len(Raw_Data_2)):
        Forecast[x] = (Coefficient_Array * test[x]).sum()
        Error[x] = (Raw_Data_2[Raw_Data_2.columns[0]].iloc[x]) - Forecast[x]
        Loss[x] = max((Quantile*Error[x]),((Quantile-1)*Error[x]))

    Total_Loss = np.sum(Loss)
    return Total_Loss

def QRegression_Max(params):
    res = spop.minimize(MC_Corr, params, method = 'Nelder-Mead')
    params = res.x
    Total_Loss = float(res.fun)

    Raw_Data_2 = Raw_Data_1[['Returns ICE TTF Cal25', 'Returns Dec-24 UKA', 'Returns Jan-25 BRENT']]
    Raw_Data_2.columns = Raw_Data_2.columns.str.replace('Returns ', '')
    Raw_Data_2['Constant'] = 1
    Raw_Data_2 = Raw_Data_2.iloc[:, [0, 3, 1, 2]]
    Raw_Data_3 = Raw_Data_2.copy()
    Raw_Data_4 = Raw_Data_3.iloc[:, [1, 2, 3]]

    Sample_Size = len(Raw_Data_3)
    Quantile = 0.99

    Forecast = np.zeros(len(Raw_Data_3))
    Error = np.zeros(len(Raw_Data_3))
    Loss = np.zeros(len(Raw_Data_3))

    test = (Raw_Data_3.iloc[:, [1, 2, 3]]).to_numpy()
    for x in range(0, len(Raw_Data_3)):
        Forecast[x] = (params * test[x]).sum()
        Error[x] = (Raw_Data_3[Raw_Data_3.columns[0]].iloc[x]) - Forecast[x]
        Loss[x] = max((Quantile * Error[x]), ((Quantile - 1) * Error[x]))

    Error_Quantile = np.percentile(Error,Quantile*100)
    StDev_Error = sts.stdev(Error)
    IQR_134 = (np.percentile(Error,75)-np.percentile(Error,25))/1.34
    Df = len(Raw_Data_3.columns)-1
    Bandwidth = 0.9 * min(StDev_Error,IQR_134) * (Sample_Size**(-1/5))

    Kernel = np.zeros(Sample_Size)
    for k in range(0,Sample_Size):
        Kernel[k] = t.pdf((Error_Quantile - Error[k])/Bandwidth, Sample_Size-Df)
    Kernel_Density = np.sum(Kernel)/(Sample_Size*Bandwidth)

    Covariance_Matrix = ((Quantile * (1 - Quantile)) / (Kernel_Density ** 2)) * (
        np.linalg.inv(np.matmul(np.transpose(Raw_Data_4), Raw_Data_4)))

    Standard_Error = np.zeros(Df)
    for SE in range(0,Df):
        Standard_Error[SE] = np.sqrt(Covariance_Matrix[SE][SE])

    t_stat_matrix = params / Standard_Error
    p_value_matrix = 2*(t.sf(abs(t_stat_matrix),Sample_Size-Df))

    #Print Parameters
    print(f"\nQuantile Regression Parameters:")
    print('Constant Coefficient: ' + str(round(params[0],6)))
    print(str(Raw_Data_3.columns[1]) + ' Coefficient: ' + str(round(params[1], 6)))
    print(str(Raw_Data_3.columns[2]) + ' Coefficient: ' + str(round(params[2], 6)))
    print(f"\nStandard Error Matrix:")
    print(Standard_Error)
    print(f"\nT_Stat Matrix:")
    print(t_stat_matrix)
    print(f"\np Value Matrix:")
    print(p_value_matrix)
    print(f"\nCovariance Matrix:")
    print(Covariance_Matrix)
    print(f"\nTotal Loss: " + str(round(Total_Loss,6)))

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
    Correlation(Raw_Data_1)
    Monte_Carlo_Correlation(Raw_Data_1, 'Returns ICE TTF Cal25','Returns Dec-24 UKA', 'Returns Jan-25 BRENT')
    QRegression_Max([0.1,0.1,0.1])
















