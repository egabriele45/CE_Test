import requests, os, warnings, json, pandas as pd, numpy as np, matplotlib.pyplot as plt
from datetime import datetime, timedelta
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error

warnings.simplefilter('ignore')

def Train_Test_Split_Data(data,days_testing):
    max_tenor_date = max(data.index) + timedelta(minutes=30)
    data_train = data.iloc[data.index < np.datetime64(max_tenor_date - timedelta(days=days_testing))]
    data_test = data.iloc[data.index >= np.datetime64(max_tenor_date - timedelta(days=days_testing))]
    return data_train, data_test

def Settlement_Data_Alter(settlement_periods):
    if settlement_periods < 3:
        return 1
    else:
        return 0

def Datetime_Column(data):
    df1 = data.copy()

    df1['Hour'] = (((df1['SETTLEMENT_PERIOD'] - 1) // 2) + 23) % 24
    df1['Minute'] = (df1['SETTLEMENT_PERIOD'] - 1) % 2 * 30

    df1['SETTLEMENT_DATE'] = pd.to_datetime(df1['SETTLEMENT_DATE'])
    df1['Change'] = df1['SETTLEMENT_PERIOD'].apply(Settlement_Data_Alter)

    df1['Datetime'] = df1.apply(lambda row: row['SETTLEMENT_DATE'] + pd.Timedelta(hours=row['Hour'], minutes=row['Minute']), axis=1)
    df1['Datetime'] = df1['Datetime'] - pd.to_timedelta(df1['Change'], unit='D')
    df1 = df1.drop(columns=['SETTLEMENT_DATE', 'SETTLEMENT_PERIOD', 'Hour', 'Minute','Change'])
    df1 = df1.set_index(['Datetime'])
    return df1

def Join_Df(df1,df2):
    Joined_df = df1.join(df2, how='left', on=df1.index)
    Joined_df = Joined_df.drop(columns=['key_0'])
    return Joined_df

def Demand_History():

    # Historic Demand, Solar & Wind Generation (Embedded)
    url_dem_2024 = 'https://api.nationalgrideso.com/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata.csv'
    url_dem_2023 = 'https://api.nationalgrideso.com/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bf5ab335-9b40-4ea4-b93a-ab4af7bce003/download/demanddata.csv'
    url_dem_2022 = 'https://api.nationalgrideso.com/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bb44a1b5-75b1-4db2-8491-257f23385006/download/demanddata_2022.csv'
    url_dem_2021 = 'https://api.nationalgrideso.com/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/18c69c42-f20d-46f0-84e9-e279045befc6/download/demanddata_2021.csv'
    url_dem_2020 = 'https://api.nationalgrideso.com/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/33ba6857-2a55-479f-9308-e5c4c53d4381/download/demanddata_2020.csv'

    Historic_Demand_URLS = [url_dem_2020, url_dem_2021, url_dem_2022, url_dem_2023, url_dem_2024]
    dfs = []

    for url in Historic_Demand_URLS:
        response = requests.get(url, verify=False, proxies={"https": "http://127.0.0.1:9000"})

        with open('csv_file.csv', 'wb') as f:
            f.write(response.content)

        csv_file_path = 'csv_file.csv'
        df = pd.read_csv(csv_file_path)
        os.remove(csv_file_path)
        df = df.iloc[:, [0, 1, 2, 5, 7]]
        df1 = Datetime_Column(df)
        dfs.append(df1)

    dfs = pd.concat(dfs, ignore_index=False)
    dfs = dfs.iloc[2:]
    dfs = dfs.rename(columns={'ND':'National Demand','EMBEDDED_WIND_GENERATION':'Embedded Wind Generation',
                              'EMBEDDED_SOLAR_GENERATION':'Embedded Solar Generation'})

    dfs = dfs.sort_index(ascending=True)
    Dem_Hist = dfs.iloc[:,[0]]
    Embedded_Hist = dfs.iloc[:,[1,2]]
    Max_Date = Embedded_Hist.index.max()
    return Dem_Hist, Embedded_Hist, Max_Date

def Embedded_Recent(Max_Date):
    Start_Date = Max_Date
    End_Date = datetime.today()
    End_Date = End_Date.replace(hour=0, minute=0, second=0, microsecond=0)

    url_Emd_Rec = 'https://api.nationalgrideso.com/dataset/7a12172a-939c-404c-b581-a6128b74f588/resource/177f6fa4-ae49-4182-81ea-0c6b35f26ca6/download/demanddataupdate.csv'

    response = requests.get(url_Emd_Rec, verify=False, proxies={"https": "http://127.0.0.1:9000"})

    with open('csv_file.csv', 'wb') as f:
        f.write(response.content)

    csv_file_path = 'csv_file.csv'
    df = pd.read_csv(csv_file_path)
    os.remove(csv_file_path)
    df = df[['SETTLEMENT_DATE','SETTLEMENT_PERIOD','EMBEDDED_WIND_GENERATION','EMBEDDED_SOLAR_GENERATION']]
    df = df.rename(columns={'EMBEDDED_WIND_GENERATION':'Embedded Wind Generation','EMBEDDED_SOLAR_GENERATION':'Embedded Solar Generation'})
    df = Datetime_Column(df)
    df = df[(df.index > Start_Date) & (df.index < End_Date)]
    return df

def Wind_Generation():
    today_plus_one = (datetime.today()+timedelta(days=1)).strftime("%Y-%m-%d")

    url_gen_wind = f'https://data.elexon.co.uk/bmrs/api/v1/datasets/AGWS/stream?publishDateTimeFrom=2020-01-01T00%3A00%3A00Z&publishDateTimeTo={today_plus_one}T00%3A00%3A00Z'

    df_wind = requests.get(url_gen_wind, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    df_wind = df_wind.text
    df_wind = json.loads(df_wind)
    df_wind = pd.DataFrame(df_wind)
    df_wind = df_wind[['quantity', 'psrType', 'startTime']]
    df_wind = df_wind[(df_wind['psrType'] == 'Wind Offshore') | (df_wind['psrType'] == 'Wind Onshore')]

    df_wind = df_wind.rename(columns={'startTime':'Datetime'})
    df_wind['Datetime'] = pd.to_datetime(df_wind['Datetime'])
    df_wind['Datetime'] = df_wind['Datetime'].dt.tz_localize(tz=None)

    aggregates = {'psrType': 'first', 'quantity': 'sum'}
    df_wind = df_wind.groupby(df_wind['Datetime']).aggregate(aggregates)

    df_wind = df_wind.sort_index(ascending=True)
    df_wind = df_wind.iloc[2:, [1]]
    df_wind = df_wind.rename(columns={'quantity': 'Wind Generation'})

    df_wind = df_wind[df_wind.index < pd.Timestamp.now().normalize()]
    return df_wind

def Recent_Demand():
    Date_Required = datetime.today()-timedelta(weeks=3)+timedelta(days=1)
    Date_Required = Date_Required.strftime("%Y-%m-%d")
    Today = (datetime.today()).strftime("%Y-%m-%d")
    url_dem_hist_rec = (f'https://data.elexon.co.uk/bmrs/api/v1/demand/outturn?settlementDateFrom={Date_Required}&'
                        f'settlementDateTo={Today}&settlementPeriod=1&settlementPeriod=2&settlementPeriod=3&'
                        f'settlementPeriod=4&settlementPeriod=5&settlementPeriod=6&settlementPeriod=7&'
                        f'settlementPeriod=8&settlementPeriod=9&settlementPeriod=10&settlementPeriod=11&'
                        f'settlementPeriod=12&settlementPeriod=13&settlementPeriod=14&settlementPeriod=15&'
                        f'settlementPeriod=16&settlementPeriod=17&settlementPeriod=18&settlementPeriod=19&'
                        f'settlementPeriod=20&settlementPeriod=21&settlementPeriod=22&settlementPeriod=23&'
                        f'settlementPeriod=24&settlementPeriod=25&settlementPeriod=26&settlementPeriod=27&'
                        f'settlementPeriod=28&settlementPeriod=29&settlementPeriod=30&settlementPeriod=31&'
                        f'settlementPeriod=32&settlementPeriod=33&settlementPeriod=34&settlementPeriod=35&'
                        f'settlementPeriod=36&settlementPeriod=37&settlementPeriod=38&settlementPeriod=39&'
                        f'settlementPeriod=40&settlementPeriod=41&settlementPeriod=42&settlementPeriod=43&'
                        f'settlementPeriod=44&settlementPeriod=45&settlementPeriod=46&settlementPeriod=47&'
                        f'settlementPeriod=48&format=json')

    Dem_Recent = requests.get(url_dem_hist_rec, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    Dem_Recent = Dem_Recent.text
    Dem_Recent = json.loads(Dem_Recent)
    Dem_Recent = Dem_Recent['data']
    Dem_Recent_df = pd.DataFrame(Dem_Recent)
    Dem_Recent_df = Dem_Recent_df[['startTime','initialDemandOutturn']]
    Dem_Recent_df = Dem_Recent_df.rename(columns={'startTime':'Datetime','initialDemandOutturn':'National Demand'})
    Dem_Recent_df['Datetime'] = pd.to_datetime(Dem_Recent_df['Datetime'])
    Dem_Recent_df['Datetime'] = Dem_Recent_df['Datetime'].dt.tz_localize(tz=None)
    Dem_Recent_df = Dem_Recent_df[Dem_Recent_df['Datetime'] < (pd.Timestamp(datetime.now().date()))]
    Dem_Recent_df = Dem_Recent_df.set_index('Datetime')
    return Dem_Recent_df

def Get_Historical_Data():
    # Demand  + Embedded Generation
    Demand_History_df, Embedded_History_df, Max_Date = Demand_History()
    Embedded_History2_df = Embedded_Recent(Max_Date)
    Embedded_History_df = pd.concat([Embedded_History_df, Embedded_History2_df])
    Recent_Demand_df = Recent_Demand()
    Demand_df = pd.concat([Demand_History_df, Recent_Demand_df])

    # Wind Generation
    Wind_Generation_df = Wind_Generation()

    # Join dataframes together
    Features_df = Join_Df(Embedded_History_df, Demand_df)
    Features_df = Join_Df(Features_df, Wind_Generation_df)

    # Fill Wind generation data using yesterdays and tomorrows average
    Features_df['Wind Generation'] = (Features_df['Wind Generation'].fillna(
        Features_df['Wind Generation'].shift(48)).ffill() + Features_df['Wind Generation'].fillna(
        Features_df['Wind Generation'].shift(-48)).ffill()) / 2

    # Calculate Total Wind Generation
    Features_df['Wind Generation'] = Features_df['Wind Generation'] + Features_df['Embedded Wind Generation']
    Features_df = Features_df.drop(columns={'Embedded Wind Generation'})

    nan_count = Features_df.isnull().sum()
    print(nan_count)

    Features_df = Features_df.fillna(Features_df.shift(-48))

    separate_dfs = {}

    # Iterate over each column and create a new DataFrame
    for column in Features_df.columns:
        separate_dfs[column] = pd.DataFrame(Features_df[column])

    # Accessing the separate DataFrames
    Solar_Generation = separate_dfs['Embedded Solar Generation']
    National_Demand = separate_dfs['National Demand']
    Wind_Generation1 = separate_dfs['Wind Generation']

    return Solar_Generation, National_Demand, Wind_Generation1

# Winter's and Holts model that uses seasonality and trend to forecast data
def Winters_Holts(data, train_and_test_days, test_days, forecast_lookback_days,
                  days_to_forecast, seasonality, model_type):

    # Picking recent x number of days and splitting into training and testing data
    model_data = data.iloc[data.index >= np.datetime64(datetime.now().date() - timedelta(days=train_and_test_days))]
    train, test = Train_Test_Split_Data(model_data, test_days)

    # Choose which type of model you require
    if model_type == "A":
        model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=seasonality)
    elif model_type == "M":
        model = ExponentialSmoothing(train, trend='mul', seasonal='mul', seasonal_periods=seasonality)
    else:
        assert model_type == "A" or model_type == "M", "Model Type can only be A or M"

    # Fitting Winter's Holts model to data
    WH = model.fit(optimized=True)
    WH_test = WH.forecast(steps=48 * test_days)
    WH_test = pd.DataFrame(WH_test)

    # Calculating Mean absolute average of data
    MAE_DF = test.copy()
    MAE_DF = Join_Df(MAE_DF, WH_test)
    MAE = mean_absolute_error(MAE_DF[MAE_DF.columns[0]].to_list(),
                              MAE_DF[MAE_DF.columns[1]].to_list())

    print(f"Mean Absolute Error for testing: {MAE}")

    plt.figure(figsize=(10, 6))
    plt.title(f"{data.columns[0]} Training and Testing using Winter's Holts Method")
    plt.plot(train, label='Train Data')
    plt.plot(MAE_DF[MAE_DF.columns[0]], label='Test Data')
    plt.plot(MAE_DF[MAE_DF.columns[1]], label='Forecast Data')
    plt.legend()
    plt.show()

    # Pick x number of days to forecast future data
    forecast_data = data.iloc[
        data.index >= np.datetime64(datetime.now().date() - timedelta(days=forecast_lookback_days))]

    if model_type == "A":
        forecast_model = ExponentialSmoothing(forecast_data, trend='add', seasonal='add', seasonal_periods=seasonality)
    elif model_type == "M":
        forecast_model = ExponentialSmoothing(forecast_data, trend='mul', seasonal='mul', seasonal_periods=seasonality)
    else:
        assert model_type == "A" or model_type == "M", "Model Type can only be A or M"

    WH_Forecast = forecast_model.fit(optimized=True)
    forecast = WH_Forecast.forecast(steps=48 * days_to_forecast)

    plt.figure(figsize=(10, 6))
    plt.title(f"{data.columns[0]} Forecast using Winter's Holts Method")
    plt.plot(test, label='Observed')
    plt.plot(forecast, label='Forecast')
    plt.legend()
    plt.show()

    return forecast

if __name__ == '__main__':

    # Retrieve historical Generation/Demand data from API's
    Solar_Generation, National_Demand, Wind_Generation1 = Get_Historical_Data()

    # If any data point is non-positive (i.e >= 0) then must change
    for dataset in [Solar_Generation, National_Demand, Wind_Generation1]:
        if (dataset[dataset.columns[0]].values <= 0).any():
            print(f"{dataset.columns[0]} contains non-positive values")
            dataset[dataset.columns[0]] = dataset[dataset.columns[0]] + 0.01
        else:
            continue

    # Winter's and Holts model
    Winters_Holts(National_Demand, 14, 7,
                  7, 7, 48, "M")

    # Winter's and Holts model
    Winters_Holts(Solar_Generation, 14, 7,
                  7, 7, 48, "M")

    # Winter's and Holts model
    Winters_Holts(Wind_Generation1, 14, 7,
                  7, 7, 48, "M")








