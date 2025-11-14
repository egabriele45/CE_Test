import numpy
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
import statsmodels.api as sm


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

def Line_Plot_2(dates, column1, label1, column2, label2, x_axis_label, y_axis_label, plot_title):
    # Plot VaR / CVaR
    f, ax = plt.subplots(1, 1, figsize=(12, 8))

    ax.plot(dates, column1, color="red", label=label1,
            linestyle="-")
    ax.plot(dates, column2, color="blue", label=label2,
            linestyle="-")

    custom_xlim = (min(dates), max(dates))
    plt.setp(ax, xlim=custom_xlim)

    ax.set_xlabel(x_axis_label, fontsize=14)
    ax.set_ylabel(y_axis_label, fontsize=14)
    ax.set_title(plot_title, fontsize=15)

    ax.tick_params(axis='both', labelsize=13)
    ax.legend(fontsize=12, loc="upper right")
    plt.gcf().autofmt_xdate(rotation=0, ha='center')
    plt.show()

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

# Calculate RSI
def Returns_RSI(params):
    # Look back at RSI_Period to calculate RSI

    # RSI between 0 and 100
    rsi_period = int(round(params[0],0))
    rsi_oversold = int(round(params[1],0))
    rsi_overbought = int(round(params[2],0))

    #Trading Fee
    fee = 0.0005

    Raw_Data1 = Raw_Data.copy()

    Raw_Data1['Returns'] = Raw_Data1[Raw_Data1.columns[0]].pct_change()
    Raw_Data1['Up'] = np.maximum(Raw_Data1[Raw_Data1.columns[0]].diff(), 0)
    Raw_Data1['Down'] = np.maximum(-Raw_Data1[Raw_Data1.columns[0]].diff(), 0)
    Raw_Data1['RS'] = Raw_Data1['Up'].rolling(rsi_period).mean() / Raw_Data1['Down'].rolling(rsi_period).mean()
    Raw_Data1['RSI'] = 100 - 100 / (1 + Raw_Data1['RS'])

    start = rsi_period
    Raw_Data1['signal'] = 1 * (Raw_Data1['RSI'] < rsi_oversold) - 1 * (Raw_Data1['RSI'] > rsi_overbought)

    RSI_return = np.array(Raw_Data1['Returns'][start + 1:]) * np.array(Raw_Data1['signal'][start:-1]) - fee * abs(
        np.array(Raw_Data1['signal'][start + 1:]) - np.array(Raw_Data1['signal'][start:-1]))
    RSI = np.prod(1 + RSI_return) ** (252 / len(RSI_return)) - 1
    return -(RSI)

# Constraint so Overbought parameter is higher than oversold parameter
def constraint(x):
    return x[2] - x[1]

def Returns_RSI_Max(params,method1):

    Raw_Data_1 = Raw_Data.copy()
    Sample_Size = len(Raw_Data_1)

    cons = ({'type': 'eq', 'fun': constraint})
    res_returns = spop.minimize(Returns_RSI, params, method=method1,bounds=((1,Sample_Size),(1,100),(1,100)), constraints=cons)

    rsi_period = int(round(res_returns.x[0],0))
    rsi_oversold = int(round(res_returns.x[1],0))
    rsi_overbought = int(round(res_returns.x[2],0))

    Max_Returns = -float(res_returns.fun)

    fee = 0.0005

    Raw_Data_1['Returns'] = Raw_Data_1[Raw_Data_1.columns[0]].pct_change()
    Raw_Data_1['Up'] = np.maximum(Raw_Data_1[Raw_Data_1.columns[0]].diff(), 0)
    Raw_Data_1['Down'] = np.maximum(-Raw_Data_1[Raw_Data_1.columns[0]].diff(), 0)
    Raw_Data_1['RS'] = Raw_Data_1['Up'].rolling(rsi_period).mean() / Raw_Data_1['Down'].rolling(rsi_period).mean()
    Raw_Data_1['RSI'] = 100 - 100 / (1 + Raw_Data_1['RS'])

    start = rsi_period
    Raw_Data_1['signal'] = 1 * (Raw_Data_1['RSI'] < rsi_oversold) - 1 * (Raw_Data_1['RSI'] > rsi_overbought)

    BnH_return = np.array(Raw_Data_1['Returns'][start + 1:])
    RSI_return = np.array(Raw_Data_1['Returns'][start + 1:]) * np.array(Raw_Data_1['signal'][start:-1]) - fee * abs(
        np.array(Raw_Data_1['signal'][start + 1:]) - np.array(Raw_Data_1['signal'][start:-1]))
    BnH = np.prod(1 + BnH_return) ** (252 / len(BnH_return)) - 1
    BnH_risk = np.std(BnH_return) * (252) ** (1 / 2)
    RSI_risk = np.std(RSI_return) * (252) ** (1 / 2)

    print(f'Parameters:\nPeriod: {rsi_period}\nOversold Level: {rsi_oversold}\nOverbought Level: {rsi_overbought}')
    print(f'Annualised Buy-and-Hold strategy return: ' + str(round(100*BnH,2)) + '% and risk: ' + str(round(100*BnH_risk,2)) + '%')
    print(f'Annualised RSI return: ' + str(round(100 * Max_Returns, 2)) + '% and risk: ' + str(round(100 * RSI_risk, 2)) + '%')

    BnH_Cum = np.append(1,np.cumprod(1+BnH_return))
    RSI_Cum = np.append(1,np.cumprod(1+RSI_return))
    Return_Output_df = pd.DataFrame({'Date':Raw_Data_1.index[start:],'BH':BnH_Cum,'RSI':RSI_Cum})
    Line_Plot_2(Return_Output_df['Date'],Return_Output_df['BH'],'Buy-Hold',Return_Output_df['RSI'],'RSI-Return','Date','Returns',f'Algo-Trading RSI vs Buy-Hold using {method1}')

def MACD_Returns(params):

    #short and long moving average
    short_ma = int(round(params[0],0))
    long_ma = int(round(params[1],0))

    fee = 0.0005

    Raw_Data2 = Raw_Data.copy()
    Raw_Data2['MA'+str(short_ma)] = Raw_Data2[Raw_Data2.columns[0]].rolling(short_ma).mean()
    Raw_Data2['MA'+str(long_ma)] = Raw_Data2[Raw_Data2.columns[0]].rolling(long_ma).mean()
    Raw_Data2['Returns'] = Raw_Data2[Raw_Data2.columns[0]].pct_change()

    start = long_ma
    Raw_Data2['Signal'] = 2 * (Raw_Data2['MA' + str(short_ma)] > Raw_Data2['MA' + str(long_ma)]) - 1
    MACD_Return = np.array(Raw_Data2['Returns'][start+1:])*np.array(Raw_Data2['Signal'][start:-1]) - fee * abs(
        np.array(Raw_Data2['Signal'][start + 1:]) - np.array(Raw_Data2['Signal'][start:-1]))
    MACD = np.prod(1 + MACD_Return) ** (252 / len(MACD_Return)) - 1

    return -(MACD)

def constraint1(x):
    return x[1] - x[0]

def Returns_MACD_Max(params,method1):

    Raw_Data_2 = Raw_Data.copy()

    Sample_Size = len(Raw_Data_2)

    cons = ({'type': 'eq', 'fun': constraint1})
    res_returns = spop.minimize(MACD_Returns, params, method=method1,bounds=((1,Sample_Size),(1,Sample_Size)), constraints=cons)

    short_ma = int(round(res_returns.x[0],0))
    long_ma = int(round(res_returns.x[1],0))
    Max_Returns = -float(res_returns.fun)

    fee = 0.0005

    Raw_Data_2['MA' + str(short_ma)] = Raw_Data_2[Raw_Data_2.columns[0]].rolling(short_ma).mean()
    Raw_Data_2['MA' + str(long_ma)] = Raw_Data_2[Raw_Data_2.columns[0]].rolling(long_ma).mean()
    Raw_Data_2['Returns'] = Raw_Data_2[Raw_Data_2.columns[0]].pct_change()

    start = long_ma
    Raw_Data_2['Signal'] = 2*(Raw_Data_2['MA'+str(short_ma)] > Raw_Data_2['MA' + str(long_ma)]) - 1
    BnH_Return = np.array(Raw_Data_2['Returns'][start+1:])
    MACD_Return = np.array(Raw_Data_2['Returns'][start+1:])*np.array(Raw_Data_2['Signal'][start:-1]) - fee * abs(
        np.array(Raw_Data_2['Signal'][start + 1:]) - np.array(Raw_Data_2['Signal'][start:-1]))
    BnH = np.prod(1+BnH_Return)**(252/len(BnH_Return)) - 1
    BnH_Risk = np.std(BnH_Return)*(252)**(1/2)
    MACD_Risk = np.std(MACD_Return)*(252)**(1/2)

    print(f'Parameters:\nShort Moving-Average: {short_ma}\nLong Moving-Average: {long_ma}')
    print(f'Annualised Buy-and-Hold strategy return: ' + str(round(100 * BnH, 2)) + '% and risk: ' + str(round(100 * BnH_Risk, 2)) + '%')
    print(f'Annualised MACD return: ' + str(round(100 * Max_Returns, 2)) + '% and risk: ' + str(round(100 * MACD_Risk, 2)) + '%')

    BnH_Cum = np.append(1, np.cumprod(1 + BnH_Return))
    MACD_Cum = np.append(1, np.cumprod(1 + MACD_Return))
    Return_Output_df = pd.DataFrame({'Date': Raw_Data_2.index[start:], 'BH': BnH_Cum, 'MACD': MACD_Cum})
    Line_Plot_2(Return_Output_df['Date'], Return_Output_df['BH'], 'Buy-Hold', Return_Output_df['MACD'], 'MACD-Return',
                'Date', 'Returns', f'Algo-Trading MACD vs Buy-Hold using {method1}')


def SR_Returns(params):
    fee = 0.0005

    # Sell signal 0.7, only sell if it 0.7, buy signal 0.3,only buy if hit 0.3
    sr_sell = params[0]
    sr_buy = params[1]

    Raw_Data3 = Raw_Data.copy()
    Raw_Data3['Returns'] = Raw_Data3[Raw_Data3.columns[0]].pct_change()
    Raw_Data3['Scaled Price'] = Raw_Data3['Returns'] / 10 ** np.floor(np.log10(Raw_Data3['Returns']))
    Raw_Data3['S&R'] = Raw_Data3['Scaled Price'] % 1
    Raw_Data3['Signal'] = 1 * (Raw_Data3['S&R'] < sr_buy) - 1 * (Raw_Data3['S&R'] > sr_sell)
    SR_Return = np.array(Raw_Data3['Returns'][1:]) * np.array(Raw_Data3['Signal'][:-1]) - fee * abs(
        np.array(Raw_Data3['Signal'][1:]) - np.array(Raw_Data3['Signal'][:-1]))
    SR = np.prod(1 + SR_Return) ** (252 / len(SR_Return)) - 1

    return -(SR)

def constraint2(x):
    return x[0] - x[1]

def Returns_SR_Max(params,method1):
    cons = ({'type': 'eq', 'fun': constraint2})
    res_returns = spop.minimize(SR_Returns, params, method=method1, bounds=((0,1), (0,1)),constraints=cons)

    sr_sell = res_returns.x[0]
    sr_buy = res_returns.x[1]
    fee = 0.0005
    Max_Returns = -float(res_returns.fun)

    Raw_Data_3 = Raw_Data.copy()
    Raw_Data_3['Returns'] = Raw_Data_3[Raw_Data_3.columns[0]].pct_change()
    Raw_Data_3['Scaled Price'] = Raw_Data_3['Returns'] / 10 ** np.floor(np.log10(Raw_Data_3['Returns']))
    Raw_Data_3['S&R'] = Raw_Data_3['Scaled Price'] % 1
    Raw_Data_3['Signal'] = 1 * (Raw_Data_3['S&R'] < sr_buy) - 1 * (Raw_Data_3['S&R'] > sr_sell)

    BnH_Return = np.array(Raw_Data_3['Returns'][1:])
    BnH = np.prod(1 + BnH_Return) ** (252 / len(BnH_Return)) - 1
    BnH_Risk = np.std(BnH_Return) * (252) ** (1 / 2)

    SR_Return = np.array(Raw_Data_3['Returns'][1:]) * np.array(Raw_Data_3['Signal'][:-1]) - fee * abs(
        np.array(Raw_Data_3['Signal'][1:]) - np.array(Raw_Data_3['Signal'][:-1]))
    SR_Risk = np.std(SR_Return) * (252) ** (1 / 2)

    print(f'Parameters:\nSell Parameter: {sr_sell}\nBuy Parameter: {sr_buy}')
    print(f'Annualised Buy-and-Hold strategy return: ' + str(round(100 * BnH, 2)) + '% and risk: ' + str(
        round(100 * BnH_Risk, 2)) + '%')
    print(f'Annualised SR return: ' + str(round(100 * Max_Returns, 2)) + '% and risk: ' + str(
        round(100 * SR_Risk, 2)) + '%')

    BnH_Cum = np.append(1, np.cumprod(1 + BnH_Return))
    SR_Cum = np.append(1, np.cumprod(1 + SR_Return))
    Return_Output_df = pd.DataFrame({'Date': Raw_Data_3.index, 'BH': BnH_Cum, 'SR': SR_Cum})
    Line_Plot_2(Return_Output_df['Date'], Return_Output_df['BH'], 'Buy-Hold', Return_Output_df['SR'], 'SR-Return',
                'Date', 'Returns', f'Algo-Trading SR vs Buy-Hold using {method1}')

# Retrieve Data from Zema for 1 product
def Portfolio_Single_Data(zema_curve_name,contract,year,column_rename):
    Raw_Data = pd.DataFrame(columns=["Blank"])
    df = Zema_Data(zema_curve_name, "2020-01-01", yesterday, contract, year, column_rename)
    Raw_Data = DF_Concat(Raw_Data, df)
    Raw_Data = pd.DataFrame(Raw_Data)
    return Raw_Data

# Retive Data from Zema for 2 products
def Portfolio_Pair_Data1():
    Raw_Data4 = pd.DataFrame(columns=["Blank"])
    df = Zema_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE', "2020-01-01", yesterday,
                   'Calendar Year', 2024, 'UK Power B Cal24')
    Raw_Data4 = DF_Concat(Raw_Data4, df)
    df = Zema_Data('PW.141_EEX_FRENCH_POWER_BASELOAD.MARKET.QUOTED.CLOSE', "2020-01-01", yesterday,
                   'Calendar Year', 2024, 'FR Power B Cal24')
    Raw_Data4 = DF_JOIN(Raw_Data4, df)
    Raw_Data4 = Raw_Data4.ffill()
    Raw_Data4 = pd.DataFrame(Raw_Data4)
    Raw_Data_4 = Returns(Raw_Data4)
    Raw_Data4 = Raw_Data4[[Raw_Data4.columns[0],Raw_Data4.columns[1]]]
    Raw_Data_4.columns = Raw_Data_4.columns.str.replace('Returns ', '')
    return Raw_Data4, Raw_Data_4

def Portfolio_Pair_Data():
    data1 = get_data(jsonOutput, "EU.NG.DNG.ARGUS.NBP.GBPP.THERM.DAILY", "2020-01-01", yesterday)
    data1 = data_extract(data1)
    data1 = data1[data1['type']=='MID']
    data1 = data1.iloc[:,[1, 5]]

    data = get_data(jsonOutput, "EU.NG.DNG.ARGUS.TTF.DAILY", "2020-01-01", yesterday)
    data = data_extract(data)
    data = data[data['type'] == 'MID']
    data = data.iloc[:,[1,5]]

    df = data.merge(data1, left_on='oprDate',right_on='oprDate')
    df = df.rename(columns = {'value_x':'NBP_GBP','value_y':'TTF_EUR'})
    df.index = df['oprDate']
    df = df.iloc[:,[1,2]]
    Raw_Data4 = df.ffill()
    Raw_Data_4 = Raw_Data4.pct_change()
    Raw_Data_4 = Raw_Data_4[1:]
    return Raw_Data4, Raw_Data_4

# Cointegration Pair Trading.
# Use product 1 to predict price of product 2, if fair_value of product 2 > product 2 price then BUY, opposite SELL
# Cointegration is correlation between 2 products.
# This strategy is only good for products that have cointegration, i.e move together
# Threshold of t_stat that is relied to trade upon. Lower/more negative the better (normally less than -2.5)
def T_Stat_Strategy(t_threshold):

    # Get data and returns of each product
    Raw_Data4, Raw_Data_4 = Portfolio_Pair_Data()

    # Parameters
    fee = 0.001
    window = 252

    # Create empty arrays ready for returns, signals and t_stats to be inputted
    gross_returns = np.array([])
    net_returns = np.array([])
    t_s = np.array([])
    signal_array = np.array([])

    Raw_Data5 = Raw_Data4.copy()
    Raw_Data5 = Raw_Data5[window:len(Raw_Data5)-1]

    for t in range(window, len(Raw_Data4)-1):

        # Unit Root function: product2 = a + n*product1
        def unit_root(b):
            a = np.average(
                Raw_Data4[Raw_Data4.columns[1]][t - window:t] - b * Raw_Data4[Raw_Data4.columns[0]][t - window:t])
            fair_value = a + b * Raw_Data4[Raw_Data4.columns[0]][t - window:t]
            diff = np.array(fair_value - Raw_Data4[Raw_Data4.columns[1]][t - window:t])
            diff_diff = diff[1:] - diff[:-1]
            reg = sm.OLS(diff_diff, diff[:-1])
            res = reg.fit()
            return res.params[0] / res.bse[0]

        res1 = spop.minimize(unit_root, Raw_Data4[Raw_Data4.columns[1]][t] / Raw_Data4[Raw_Data4.columns[0]][t], method = 'Nelder-Mead')
        t_opt = res1.fun
        b_opt = float(res1.x)
        a_opt = np.average(Raw_Data4[Raw_Data4.columns[1]][t-window:t] - b_opt*Raw_Data4[Raw_Data4.columns[0]][t-window:t])
        fair_value = a_opt + b_opt*Raw_Data4[Raw_Data4.columns[0]][t]

        if t == window:
            old_signal = 0
        if t_opt > t_threshold:
            signal = 0
            gross_return = 0
        else:
            signal = np.sign(fair_value - Raw_Data4[Raw_Data4.columns[1]][t])
            gross_return = signal*Raw_Data_4[Raw_Data_4.columns[1]][t] - signal*Raw_Data_4[Raw_Data_4.columns[0]][t]

        fees = fee * abs(signal - old_signal)
        net_return = gross_return - fees
        gross_returns = np.append(gross_returns, gross_return)
        net_returns = np.append(net_returns, net_return)
        t_s = np.append(t_s, t_opt)
        signal_array = np.append(signal_array,signal)
        old_signal = signal

    Raw_Data5['Signal'] = signal_array
    Raw_Data5['T Stat'] = t_s
    Raw_Data5['Gross Return'] = gross_returns
    Raw_Data5['Net Returns'] = net_returns
    Raw_Data5['Cumulative Returns'] = Raw_Data5['Net Returns'].cumsum()

    number_of_trades = len(Raw_Data5[Raw_Data5['Signal'] != 0])
    num_lp1_sp2 = len(Raw_Data5[Raw_Data5['Signal'] == -1])
    num_sp1_lp2 = len(Raw_Data5[Raw_Data5['Signal'] == 1])

    # Print results
    print('\nT Stat Trading Strategy:')
    print(f'Number of Trades: ' + str(number_of_trades) + ' for ' + str(len(Raw_Data5)) + ' trading days' )
    print(f'Number of times short ' + Raw_Data5.columns[0] + ' and long ' + Raw_Data5.columns[1] + ' : ' + str(num_sp1_lp2))
    print(f'Number of times short ' + Raw_Data5.columns[1] + ' and long ' + Raw_Data5.columns[0] + ' : ' + str(num_lp1_sp2))
    print('Cumulative Net Return: ' + str(round((Raw_Data5['Cumulative Returns'].iloc[-1] * 100) - 100, 2)) + '%')

    # Plot results
    Line_Plot_2(Raw_Data5.index,100*Raw_Data5['Net Returns'],'Net Returns',100*Raw_Data5['Cumulative Returns'],
                'Cumulative Returns','Date','Returns (%)', 'T Stat Trading Strategy')

def Portfolio_Pair_Data2():
    data2 = get_data(jsonOutput, "EU.NG.DNG.ARGUS.NBP.GBPP.THERM.DAILY", "2020-01-01", yesterday)
    data2 = data_extract(data2)
    data2 = data2[data2['type']=='MID']
    data2 = data2.iloc[:, [1,5]]

    data1 = get_data(jsonOutput, "EU.NG.DNG.ARGUS.ZTP.EUR.MWH.DAILY", "2020-01-01", yesterday)
    data1 = data_extract(data1)
    data1 = data1[data1['type'] == 'MID']
    data1 = data1.iloc[:,[1,5]]

    data = get_data(jsonOutput, "EU.NG.DNG.ARGUS.PSV.EUR.MWH.DAILY", "2020-01-01", yesterday)
    data = data_extract(data)
    data = data[data['type'] == 'MID']
    data = data.iloc[:, [1,5]]

    df = data.merge(data1, left_on='oprDate',right_on='oprDate')
    df = df.merge(data2, left_on='oprDate',right_on='oprDate')

    df = df.rename(columns = {'value_x':'PSV_EUR','value_y':'ZTP_EUR','value':'NBP_GBP'})
    df.index = df['oprDate']
    Raw_Data5 = df.iloc[:,[1,2]]
    Raw_Data5Market = df.iloc[:,[3]]

    Raw_Data5 = Raw_Data5.ffill()
    Raw_Data5Market = Raw_Data5Market.ffill()

    Raw_Data_5 = Raw_Data5.pct_change()
    Raw_Data_5 = Raw_Data_5[1:]
    return Raw_Data5, Raw_Data5Market, Raw_Data_5


# KPSS 1 parameter function
def KPSS(b):
    a = np.average(data[data.columns[1]] - b*data[data.columns[0]])
    resid = np.array(data[data.columns[1]] - (a + b*data[data.columns[0]]))
    cum_resid = np.cumsum(resid)
    st_error = (np.sum(resid**2)/(len(resid)-2))**(1/2)
    KPSS = np.sum(cum_resid**2)/(len(resid)**2*st_error**2)
    return KPSS

# KPSS 2 parameter function
def KPSS2(kpss_params):
    a = kpss_params[0]
    b = kpss_params[1]
    resid = np.array(data[data.columns[1]] - (a + b*data[data.columns[0]]))
    cum_resid = np.cumsum(resid)
    st_error = (np.sum(resid**2)/(len(resid)-2))**(1/2)
    KPSS = np.sum(cum_resid**2)/(len(resid)**2*st_error**2)
    return KPSS

def Line_Plot_3(dates, column1, label1, column2, label2, column3, label3, x_axis_label, y_axis_label, plot_title):
    # Plot VaR / CVaR
    f, ax = plt.subplots(1, 1, figsize=(12, 8))

    ax.plot(dates, column1, color="red", label=label1,
            linestyle="-")
    ax.plot(dates, column2, color="blue", label=label2,
            linestyle="-")
    ax.plot(dates, column3, color="green", label=label3,
            linestyle="-")

    custom_xlim = (dates[0], dates[len(dates)-1])
    plt.setp(ax, xlim=custom_xlim)

    ax.set_xlabel(x_axis_label, fontsize=14)
    ax.set_ylabel(y_axis_label, fontsize=14)
    ax.set_title(plot_title, fontsize=15)

    ax.tick_params(axis='both', labelsize=13)
    ax.legend(fontsize=12, loc="upper right")
    plt.gcf().autofmt_xdate(rotation=0, ha='center')
    plt.show()

def Beta_Optimal(window,KPSS_max,unbiased,beta_loading,entry,stop_loss):
    # Advanced Pair Trading

    # Variables
    # Rolling window Length
    #window = 21
    # KPSS Statistic (95% critical value) (increase KPSS parameter to make test less conservative, more lenient)
    #KPSS_max = 0.463
    # Specifying KPSS test (1 parameter varied: unbiased or 2 parameter: unbiased) (stationary test)
    #unbiased = 1
    # Beta loading is weighting products in proportion of reverse betas to achieve higher market neutrality
    # Whether or not to perform beta-loading
    #beta_loading = 0
    fee = 0.0001
    # Optimal entry, when is divergence from KPSS interesting enough to enter trade. I.e expect to gain 2% from trade if 0.02
    #entry = 0.02
    # Exit trade if 5% down
    #stop_loss = -0.05

    # Initial start in cash
    signal = 0
    current_return = 0
    position0 = 1
    position1 = 0

    # Emtpy arrays ready to contain data
    gross_returns = np.array([])
    net_returns = np.array([])
    market_returns = np.array([])
    signals = np.array([])
    KPSS_stats = np.array([])

    for t in range(window, len(Raw_Data5)-1):
        old_signal = signal
        old_position0 = position0
        old_position1 = position1

        global data
        data = Raw_Data5[t-window:t]

        # sm.add_constant adds a columns of 1's of len(data) before the column data
        reg = sm.OLS(np.array(data[data.columns[1]]), sm.add_constant(np.array(data[data.columns[0]])))
        res = reg.fit()

        a0 = res.params[0]
        b0 = res.params[1]

        if unbiased == 1:
            res = spop.minimize(KPSS, b0, method='Nelder-Mead')
            KPSS_opt = res.fun
            b_opt = float(res.x)
            a_opt = np.average(data[data.columns[1]] - b_opt*data[data.columns[0]])

        else:
            res = spop.minimize(KPSS2, [a0,b0], method = 'Nelder-Mead')
            KPSS_opt = res.fun
            a_opt = res.x[0]
            b_opt = res.x[1]

        # Simulate Trading
        if current_return < stop_loss:
            signal = 0
            #print('Stop-Loss Triggered')

        # If we are in a position then check if equilibrium is restored, continue in position if not
        elif np.sign(Raw_Data5[Raw_Data5.columns[1]][t] - (a_opt + b_opt*Raw_Data5[Raw_Data5.columns[0]][t])) == old_signal:
            signal = old_signal

        else:
            # If pair is cointegrated
            if KPSS_opt > KPSS_max:
                signal = 0
            # If there is large enough profit opportunities (optimal entry)
            elif abs(Raw_Data5[Raw_Data5.columns[1]][t]/(a_opt + b_opt*Raw_Data5[Raw_Data5.columns[0]][t])-1) < entry:
                signal = 0
            else:
                signal = np.sign(Raw_Data5[Raw_Data5.columns[1]][t] - (a_opt + b_opt*Raw_Data5[Raw_Data5.columns[0]][t]))

        # Strategy Returns with Beta Loading
        if beta_loading == 1:
            rets0 = np.array(Raw_Data5[Raw_Data5.columns[0]][t-window:t-1])/np.array(Raw_Data5[Raw_Data5.columns[0]][t-window+1:t])-1
            rets1 = np.array(Raw_Data5[Raw_Data5.columns[1]][t-window:t-1])/np.array(Raw_Data5[Raw_Data5.columns[1]][t-window+1:t])-1
            rets_mkt = np.array(Raw_Data5Market[Raw_Data5Market.columns[0]][t-window:t-1])/np.array(Raw_Data5Market[Raw_Data5Market.columns[0]][t-window+1:t])-1

            reg = sm.OLS(rets0, sm.add_constant(rets_mkt))
            res = reg.fit()
            beta0 = res.params[1]

            reg = sm.OLS(rets1, sm.add_constant(rets_mkt))
            res = reg.fit()
            beta1 = res.params[1]

            position0 = beta1*signal
            position1 = -beta0*signal

        # Calculate Strategy Returns without Beta Loading
        else:
            position0 = signal
            position1 = -signal

        # Calculating Returns
        gross = (position0*(Raw_Data5[Raw_Data5.columns[0]][t+1]/Raw_Data5[Raw_Data5.columns[0]][t] - 1) +
                 position1*(Raw_Data5[Raw_Data5.columns[1]][t+1]/Raw_Data5[Raw_Data5.columns[1]][t] - 1))
        net = gross - fee*(abs(position0 - old_position0) + abs(position1 - old_position1))
        market = Raw_Data5Market[Raw_Data5Market.columns[0]][t+1]/Raw_Data5Market[Raw_Data5Market.columns[0]][t] - 1

        if signal == old_signal:
            current_return = (1+current_return)*(1+gross)-1
        else:
            current_return = gross

        # Populating Arrays
        KPSS_stats = np.append(KPSS_stats, KPSS_opt)
        signals = np.append(signals, signal)
        gross_returns = np.append(gross_returns, gross)
        net_returns = np.append(net_returns, net)
        market_returns = np.append(market_returns, market)

    Strategy_df = pd.DataFrame({'KPSS':KPSS_stats,'Signal':signals,'Daily Gross':gross_returns,'Daily Net':net_returns,'Daily Market':market_returns}, index=Raw_Data_5.index[window:])
    for columns1 in ['Gross', 'Net', 'Market']:
        Strategy_df[columns1 + ' Returns'] = 100*Strategy_df['Daily ' + columns1].cumsum()
    Line_Plot_3(Strategy_df.index, Strategy_df['Gross Returns'],'Gross Returns',Strategy_df['Net Returns'],'Net Returns',Strategy_df['Market Returns'],'Market Returns','Date','Returns (%)','Optimal Entry & Beta Loading Algo Trading')

    print(f"\nOptimal Entry & Beta Loading Algo Trading for Entry {100*entry}% and Stop Loss {abs(100*stop_loss)}%")
    print('Cumulative Net Return: ' + str(round((Strategy_df['Net Returns'].iloc[-1]), 2)) + '%')
    print('Cumulative Market Return: ' + str(round((Strategy_df['Market Returns'].iloc[-1]), 2)) + '%')
    return Strategy_df

# Bollingers Bands Trading Strategy
def Bollinger_Bands(lookback, width):
    # Looking back 20 trading days, typical for Bollinger
    #lookback = 20
    # How many S.D of price to define trading range of price
    #width = 2
    fee = 0.0001

    Raw_Data6 = Portfolio_Single_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE',
                                      'EU Winter (October to March)', 2024, 'Win-24 UK Power')

    Raw_Data6['MA'] = Raw_Data6[Raw_Data6.columns[0]].rolling(lookback).mean()
    Raw_Data6['Std'] = Raw_Data6[Raw_Data6.columns[0]].rolling(lookback).std()

    Raw_Data6['Upper'] = Raw_Data6['MA'] + width * Raw_Data6['Std']
    Raw_Data6['Lower'] = Raw_Data6['MA'] - width * Raw_Data6['Std']

    # Use previous days returns so strategy not forward looking
    Raw_Data6['Return'] = Raw_Data6[Raw_Data6.columns[0]].pct_change().shift(-1).fillna(0)

    # For Bollinger bands, it is relative position of current price to upper/lower bounds
    # Long stock if price goes below or at lower band, short stock if at or above upper bound, remain in position until hit MA
    Raw_Data6['Impulse'] = (Raw_Data6[Raw_Data6.columns[0]] - Raw_Data6['Lower'])/(Raw_Data6['Upper'] - Raw_Data6['Lower'])
    Raw_Data6 = Raw_Data6.dropna(axis=0)

    old_signal = 0
    signals = np.array([])
    gross = np.array([])
    net = np.array([])

    for t in range(0, len(Raw_Data6)):

        # If price is at upper bound then short stock
        if Raw_Data6['Impulse'][t] >= 1:
            signal = -1
        # If price is at lower bound then long stock
        elif Raw_Data6['Impulse'][t] <= 0:
            signal = 1
        # If long, look to sell if hit MA, if short, look to buy if hit MA
        elif old_signal*(Raw_Data6['Impulse'][t] - 0.5) > 0:
            signal = 0
        # Otherwise keep previous trading signal
        else:
            signal = old_signal

        gross_return = signal * Raw_Data6['Return'][t]
        net_return = gross_return - fee*abs(signal - old_signal)
        signals = np.append(signals,signal)
        gross = np.append(gross, gross_return)
        net = np.append(net, net_return)
        old_signal = signal

    Output_df = pd.DataFrame(
        {'Signals': signals, 'Daily Gross': gross, 'Daily Net': net}, index=Raw_Data6.index)

    for columns2 in ['Gross', 'Net']:
        Output_df[columns2 + ' Returns'] = 100*Output_df['Daily ' + columns2].cumsum()

    Line_Plot_2(Output_df.index, Output_df['Gross Returns'], 'Gross Returns', Output_df['Net Returns'],
                'Net Returns', 'Date', 'Returns (%)',
                'Bollinger Bands Trading Strategy')

    print(f"\nBollinger Bands Trading Strategy using lookback of {lookback} days and width of {width}")
    print('Cumulative Net Return: ' + str(round((Output_df['Net Returns'].iloc[-1]), 2)) + '%')
    return Output_df

if __name__ == '__main__':

    jsonOutput = get_token()

    Raw_Data = Portfolio_Single_Data('PW.531_EEX_UK_POWER_BASELOAD.MARKET.QUOTED.CLOSE','Calendar Year',2025, "UK Power B Cal25")
    Raw_Data5, Raw_Data5Market, Raw_Data_5 = Portfolio_Pair_Data2()


    #methods = ['Nelder-Mead','SLSQP','trust-constr']
    methods = ['Nelder-Mead']
    
    for meth in methods:
        print(f'\nOptimal Parameters using {meth}')
        Returns_RSI_Max([14,30,70],meth)
    for meth1 in methods:
        print(f'\nOptimal Parameters using {meth1}')
        Returns_MACD_Max([5,12],meth1)
    for meth2 in methods:
        print(f'\nOptimal Parameters using {meth2}')
        Returns_SR_Max([0.7,0.3],meth2)

    Beta_Optimal(21,0.463,1,0,0.02,-0.05)
    #Beta_Optimal(21, 0.463, 1, 1, 0.02, -0.05)

    T_Stat_Strategy(-2.75)

    Bollinger_Bands(20,2)




