import pandas as pd
import os, requests, json, subprocess, urllib3, holidays
import warnings
from datetime import datetime, timedelta, date

warnings.simplefilter('ignore')

def Get_Power_Prices(ZemaName, ref_source, price_column_rename):
    # Step 1: Login
    login_url = "https://centrica.zemacloud.com/datadirect-nonsso/api/v1/login"
    login_headers = {
        "Authorization": "Basic Og==",
        "Content-Type": "application/x-www-form-urlencoded"
    }
    login_body = {
        "username": "marketdata_powerbi",
        "password": "W@!WO$p7Bl2ufr",
        "client": "Centrica",
        "rememberMe": "true"
    }

    login_response = requests.post(
        login_url,
        headers=login_headers,
        data=login_body,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    login_response.raise_for_status()
    session_token = login_response.json()["data"]["ZE-REST-Session"]

    # Step 2: Fetch data
    data_url = f"https://centrica.zemacloud.com/datadirect-nonsso/api/v1/curve/data/groups/ALL/curves/{ZemaName}"
    data_headers = {
        "ZE-Rest-Session": session_token
    }
    data_params = {
        "startDate": "2021-12-31",
        "endDate": datetime.today().date()-timedelta(days=1)
    }

    data_response = requests.get(
        data_url,
        headers=data_headers,
        params=data_params,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    data_response.raise_for_status()
    data_json = data_response.json()

    # Step 3: Convert to DataFrame
    df = pd.json_normalize(data_json, 'data')
    df = df[['oprDate', 'oprHour', 'oprMinute', 'type', 'value']]
    df = df[df['type'] == ref_source]
    df = df.drop(columns='type')

    # Step 4: Adjust hour and handle 24:00
    df['oprHour'] = pd.to_numeric(df['oprHour'], errors='coerce') - 1
    mask_24 = df['oprHour'] == 24
    df.loc[mask_24, 'oprHour'] = 0
    df.loc[mask_24, 'oprDate'] = pd.to_datetime(df.loc[mask_24, 'oprDate']) + pd.Timedelta(days=1)
    df['oprDate'] = pd.to_datetime(df['oprDate']).dt.strftime('%Y-%m-%d')

    # Step 5: Create datetime column
    df['datetime'] = pd.to_datetime(
        df['oprDate'].astype(str).str.strip() + ' ' +
        df['oprHour'].astype(int).astype(str).str.zfill(2) + ':' +
        df['oprMinute'].astype(int).astype(str).str.zfill(2) + ':00',
        format='%Y-%m-%d %H:%M:%S'
    )

    df = df[['datetime','value']]

    df = df.set_index('datetime')
    df = df[df.index < pd.Timestamp(datetime.today())]
    df = df[df.index.date < datetime.today().date()]

    df = df.rename(columns={'value':price_column_rename})

    return df

def Get_Gas_Prices(ZemaName, ref_source, price_column_rename):
    # Step 1: Login
    login_url = "https://centrica.zemacloud.com/datadirect-nonsso/api/v1/login"
    login_headers = {
        "Authorization": "Basic Og==",
        "Content-Type": "application/x-www-form-urlencoded"
    }
    login_body = {
        "username": "marketdata_powerbi",
        "password": "W@!WO$p7Bl2ufr",
        "client": "Centrica",
        "rememberMe": "true"
    }

    login_response = requests.post(
        login_url,
        headers=login_headers,
        data=login_body,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    login_response.raise_for_status()
    session_token = login_response.json()["data"]["ZE-REST-Session"]

    # Step 2: Fetch data
    data_url = f"https://centrica.zemacloud.com/datadirect-nonsso/api/v1/curve/data/groups/ALL/curves/{ZemaName}"
    data_headers = {
        "ZE-Rest-Session": session_token
    }
    data_params = {
        "startDate": "2021-12-31",
        "endDate": datetime.today().date()-timedelta(days=1)
    }

    data_response = requests.get(
        data_url,
        headers=data_headers,
        params=data_params,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    data_response.raise_for_status()
    data_json = data_response.json()

    # Step 3: Convert to DataFrame
    df = pd.json_normalize(data_json, 'data')
    df = df[['oprDate', 'type', 'value']]
    df = df[df['type'] == ref_source]
    df = df.drop(columns='type')

    df = df.rename(columns={'value':price_column_rename})
    df['oprDate'] = pd.to_datetime(df['oprDate'])

    # Generate half-hourly timestamps and assign prices
    half_hourly_rows = []

    for _, row in df.iterrows():
        date = row['oprDate']
        price = row['NBP_Price']
        for i in range(48):  # 48 half-hour intervals in a day
            timestamp = date + pd.Timedelta(minutes=30 * i)
            half_hourly_rows.append({'timestamp': timestamp, 'NBP_Price': price})

    # Create the half-hourly DataFrame
    df = pd.DataFrame(half_hourly_rows)

    # Optional: set timestamp as index
    df.set_index('timestamp', inplace=True)

    return df

def Get_Gas_Future_Prices(ZemaName, ref_source, price_column_rename):
    # Step 1: Login
    login_url = "https://centrica.zemacloud.com/datadirect-nonsso/api/v1/login"
    login_headers = {
        "Authorization": "Basic Og==",
        "Content-Type": "application/x-www-form-urlencoded"
    }
    login_body = {
        "username": "marketdata_powerbi",
        "password": "W@!WO$p7Bl2ufr",
        "client": "Centrica",
        "rememberMe": "true"
    }

    login_response = requests.post(
        login_url,
        headers=login_headers,
        data=login_body,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    login_response.raise_for_status()
    session_token = login_response.json()["data"]["ZE-REST-Session"]

    # Step 2: Fetch data
    data_url = f"https://centrica.zemacloud.com/datadirect-nonsso/api/v1/curve/data/groups/ALL/curves/{ZemaName}"
    data_headers = {
        "ZE-Rest-Session": session_token
    }
    data_params = {
        "startDate": datetime.today().date()-timedelta(days=1),
        "endDate": datetime.today().date()-timedelta(days=1)
    }

    data_response = requests.get(
        data_url,
        headers=data_headers,
        params=data_params,
        verify=False,
        proxies={"https": "http://127.0.0.1:9000"}
    )
    data_response.raise_for_status()
    data_json = data_response.json()

    # Step 3: Convert to DataFrame
    df = pd.json_normalize(data_json, 'data')
    df = df[['contractStart', 'type', 'value']]
    df = df[df['type'] == ref_source]
    df = df.drop(columns='type')

    df['contractStart'] = pd.to_datetime(df['contractStart'])
    df['contractStart'] = df['contractStart'].dt.date
    df = df.rename(columns={'value':price_column_rename})

    df['contractStart'] = pd.to_datetime(df['contractStart'])

    # Generate half-hourly timestamps and assign prices
    half_hourly_rows = []

    for _, row in df.iterrows():
        date = row['contractStart']
        price = row['NBP_Price']
        for i in range(48):  # 48 half-hour intervals in a day
            timestamp = date + pd.Timedelta(minutes=30 * i)
            half_hourly_rows.append({'timestamp': timestamp, 'NBP_Price': price})

    # Create the half-hourly DataFrame
    df = pd.DataFrame(half_hourly_rows)

    # Optional: set timestamp as index
    df.set_index('timestamp', inplace=True)

    return df

def Settlement_Data_Alter(settlement_periods):
    if settlement_periods < 3:
        return 1
    else:
        return 0

def Time_Features(time):
    Dayofyear = time.dayofyear
    Dayofweek = time.dayofweek + 1
    Quarter = time.quarter
    Month = time.month
    Year = time.year
    DayofMonth = time.day
    Week = time.isocalendar().week
    return Dayofyear, Dayofweek, Quarter, Month, Year, DayofMonth, Week

def Join_Df(df1,df2):
    Joined_df = df1.join(df2, how='left', on=df1.index)
    Joined_df = Joined_df.drop(columns=['key_0'])
    return Joined_df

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

def Demand_History():

    # Historic Demand, Solar & Wind Generation (Embedded)
    url_dem_2025 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/b2bde559-3455-4021-b179-dfe60c0337b0/download/demanddata_2025.csv'
    url_dem_2024 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata_2024.csv'
    url_dem_2023 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bf5ab335-9b40-4ea4-b93a-ab4af7bce003/download/demanddata_2023.csv'
    url_dem_2022 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bb44a1b5-75b1-4db2-8491-257f23385006/download/demanddata_2022.csv'
    url_dem_2021 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/18c69c42-f20d-46f0-84e9-e279045befc6/download/demanddata_2021.csv'
    url_dem_2020 = 'https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/33ba6857-2a55-479f-9308-e5c4c53d4381/download/demanddata_2020.csv'

    Historic_Demand_URLS = [url_dem_2020, url_dem_2021, url_dem_2022, url_dem_2023, url_dem_2024, url_dem_2025]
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

    url_Emd_Rec = 'https://api.neso.energy/dataset/7a12172a-939c-404c-b581-a6128b74f588/resource/177f6fa4-ae49-4182-81ea-0c6b35f26ca6/download/demanddataupdate.csv'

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


def DA_Demand():
    DA_demand_url = f'https://data.elexon.co.uk/bmrs/api/v1/forecast/demand/day-ahead?format=json'
    DA_demand = requests.get(DA_demand_url, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    DA_demand = DA_demand.text
    DA_demand = json.loads(DA_demand)
    DA_demand = DA_demand['data']
    DA_demand_df = pd.DataFrame(DA_demand)
    DA_demand_df = DA_demand_df.iloc[:,[0,6]]
    DA_demand_df['startTime'] = pd.to_datetime(DA_demand_df['startTime'])
    DA_demand_df = DA_demand_df.rename(columns={'startTime':'Datetime','nationalDemand':'National Demand'})

    dayofyear_tom = (datetime.today()+timedelta(days=1)).day
    DA_demand_df = DA_demand_df[DA_demand_df['Datetime'].dt.day == dayofyear_tom]
    DA_demand_df['Datetime'] = DA_demand_df['Datetime'].dt.tz_localize(tz=None)
    DA_demand_df = DA_demand_df.set_index(['Datetime'])
    return DA_demand_df

def DA_Demand2():
    today = (datetime.today()).strftime("%Y-%m-%d")
    tomorrow = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    url_da_dem_2 = f'https://data.elexon.co.uk/bmrs/api/v1/datasets/NDF/stream?publishDateTimeFrom={today}&publishDateTimeTo={tomorrow}'
    DA_Dem_2 = requests.get(url_da_dem_2, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    DA_Dem_2 = DA_Dem_2.text
    DA_Dem_2 = json.loads(DA_Dem_2)
    DA_Dem_2_df = pd.DataFrame(DA_Dem_2)
    DA_Dem_2_df = DA_Dem_2_df.iloc[:,[1,2,3]]
    DA_Dem_2_df.sort_values(by=['publishTime'], ascending=False)
    DA_Dem_2_df = DA_Dem_2_df.rename(columns={'demand':'National Demand','startTime':'Datetime'})
    DA_Dem_2_df['Datetime'] = (pd.to_datetime(DA_Dem_2_df['Datetime'])).dt.tz_localize(tz=None)

    DA_Dem_2_df = DA_Dem_2_df[DA_Dem_2_df['Datetime'].dt.day == (datetime.today() + timedelta(days=1)).day]
    DA_Dem_2_df = DA_Dem_2_df.set_index('Datetime')
    DA_Dem_2_df = DA_Dem_2_df[~DA_Dem_2_df.index.duplicated(keep='first')]
    DA_Dem_2_df = DA_Dem_2_df[['National Demand']]
    return DA_Dem_2_df

def Demand_Fourteen_DA():
    Two_Fourteen = f'https://api.neso.energy/dataset/633daec6-3e70-444a-88b0-c4cef9419d40/resource/7c0411cd-2714-4bb5-a408-adb065edf34d/download/ng-demand-14da-hh.csv'

    response = requests.get(Two_Fourteen, verify=False, proxies={"https": "http://127.0.0.1:9000"})

    with open('csv_file.csv', 'wb') as f:
        f.write(response.content)

    csv_file_path = 'csv_file.csv'
    df = pd.read_csv(csv_file_path)
    os.remove(csv_file_path)
    df = df.iloc[1:,[2,3]]
    df = df.rename(columns={'GDATETIME':'Datetime','NATIONALDEMAND':'National Demand'})
    df = df.set_index(pd.to_datetime(df['Datetime']))
    df = df.iloc[:,[1]]
    return df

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

def Wind_Forecast():
    # 14 Day Ahead Wind Forecast
    wind_forecast = 'https://api.neso.energy/dataset/2f134a4e-92e5-43b8-96c3-0dd7d92fcc52/resource/93c3048e-1dab-4057-a2a9-417540583929/download/14dawindforecast.csv'

    response = requests.get(wind_forecast, verify=False, proxies={"https": "http://127.0.0.1:9000"})

    with open('csv_file.csv', 'wb') as f:
        f.write(response.content)

    csv_file_path = 'csv_file.csv'
    df = pd.read_csv(csv_file_path)
    os.remove(csv_file_path)
    df = df[['Datetime','Wind_Forecast']]
    df['Datetime'] = (pd.to_datetime(df['Datetime'])).dt.tz_localize(tz=None)

    df = df[df['Datetime'] >= (pd.Timestamp((datetime.now() + timedelta(days=1)).date()))]
    df = df.set_index('Datetime')
    df = df.rename(columns={'Wind_Forecast':'Wind Generation'})
    return df

#Embedded Wind and Solar forecast
def Embedded_Forecast():
    # Solar Forecast and Embedded Wind Forecast
    emb_for_url = 'https://api.neso.energy/dataset/91c0c70e-0ef5-4116-b6fa-7ad084b5e0e8/resource/db6c038f-98af-4570-ab60-24d71ebd0ae5/download/embedded-forecast.csv'

    response = requests.get(emb_for_url, verify=False, proxies={"https": "http://127.0.0.1:9000"})

    with open('csv_file.csv', 'wb') as f:
        f.write(response.content)

    csv_file_path = 'csv_file.csv'
    df = pd.read_csv(csv_file_path)
    os.remove(csv_file_path)
    df = df[['DATE_GMT','TIME_GMT','EMBEDDED_WIND_FORECAST','EMBEDDED_SOLAR_FORECAST']]

    df['Datetime'] = pd.to_datetime(df['DATE_GMT'] + ' ' + df['TIME_GMT'])
    df = df.iloc[:,[4,2,3]]
    df = df[df['Datetime'] >= (pd.Timestamp((datetime.now() + timedelta(days=1)).date()))]
    df = df.set_index('Datetime')
    df = df.rename(columns = {'EMBEDDED_WIND_FORECAST':'Embedded Wind Generation','EMBEDDED_SOLAR_FORECAST':'Embedded Solar Generation'})
    return df


def Create_Lag(Features,price_rename):
    Features = Features.reset_index().drop_duplicates(subset='Datetime').set_index('Datetime')
    Features['2_week_lag'] = Features[price_rename].shift(623)
    Features = Features.dropna()
    return Features

def Weather_Data_Historical(lat, lon, start_date, end_date):
    # Function to fetch historical weather data
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "wind_speed_10m,cloudcover,precipitation,shortwave_radiation,weather_code,relative_humidity_2m,temperature_2m",
        "timezone": "Europe/London"
    }
    response = requests.get(url, params=params, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    response = response.json()
    # Convert and set index
    forecast_df = pd.DataFrame(response['hourly'])
    forecast_df['time'] = pd.to_datetime(forecast_df['time'])
    forecast_df.set_index('time', inplace=True)

    forecast_df_ffill = forecast_df.shift(48).ffill().shift(48)
    forecast_df.fillna(forecast_df_ffill, inplace=True)

    end_time = datetime.today().date()
    # Create the date range
    date_range = pd.date_range(start=start_date, end=end_time, freq='30T')

    Hist_DF = pd.DataFrame(date_range)

    Hist_DF = Hist_DF.join(forecast_df, on=Hist_DF.columns[0])
    Hist_DF = Hist_DF.set_index(Hist_DF.columns[0])
    Hist_DF = Hist_DF.ffill()
    Hist_DF = Hist_DF[:-1]

    return Hist_DF

# Function to fetch forecasted weather data
def Weather_Data_Forecast(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wind_speed_10m,cloudcover,precipitation,shortwave_radiation,weather_code,relative_humidity_2m,temperature_2m",
        "timezone": "Europe/London",
        "forecast_days": 14
    }
    response = requests.get(url, params=params, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    response = response.json()

    # Convert and set index
    forecast_df = pd.DataFrame(response['hourly'])
    forecast_df['time'] = pd.to_datetime(forecast_df['time'])
    forecast_df.set_index('time', inplace=True)

    # Define start and end times
    start_time = datetime.combine(date.today() + timedelta(days=1), datetime.min.time())
    end_time = start_time + timedelta(days=12, hours=23, minutes=30)

    # Create the date range
    date_range = pd.date_range(start=start_time, end=end_time, freq='30T')

    Forecast_DF = pd.DataFrame(date_range)

    Forecast_DF = Forecast_DF.join(forecast_df, on=Forecast_DF.columns[0])
    Forecast_DF = Forecast_DF.set_index(Forecast_DF.columns[0])
    Forecast_DF = Forecast_DF.ffill()

    return Forecast_DF

def add_bank_holiday_features(df):
    uk_holidays = holidays.UnitedKingdom()
    df['is_weekend'] = df.index.weekday >= 5
    df['is_weekend'] = df['is_weekend'].astype(int)
    df['is_bank_holiday'] = df.index.isin(uk_holidays)
    df['is_bank_holiday'] = df['is_bank_holiday'].astype(int)
    return df

def Create_Features(power_prices_curve,price_type,price_rename):

    # Historical Demand and Embedded Generation Data
    Demand_History_df, Embedded_History_df, Max_Date = Demand_History()
    Embedded_History2_df = Embedded_Recent(Max_Date)
    Embedded_History_df = pd.concat([Embedded_History_df, Embedded_History2_df])
    Recent_Demand_df = Recent_Demand()
    Demand_df = pd.concat([Demand_History_df, Recent_Demand_df])

    # Wind Generation Data
    Wind_Generation_df = Wind_Generation()

    # Join dataframes together
    #Features_df = pd.concat([Embedded_History_df, Demand_df], axis=1)

    Features_df = Embedded_History_df.merge(Demand_df, on='Datetime', how='inner')

    Features_df = Join_Df(Features_df,Wind_Generation_df)

    # Fill Wind generation data using yesterdays and tomorrows average
    Features_df['Wind Generation'] = (Features_df['Wind Generation'].fillna(Features_df['Wind Generation'].shift(48)).ffill() + Features_df['Wind Generation'].fillna(Features_df['Wind Generation'].shift(-48)).ffill())/2

    # Calculate Total Wind Generation
    Features_df['Wind Generation'] = Features_df['Wind Generation'] + Features_df['Embedded Wind Generation']
    Features_df = Features_df.drop(columns={'Embedded Wind Generation'})

    # Get Power Prices
    Power_Prices_df = Get_Power_Prices(power_prices_curve, price_type, price_rename)
    Features_df = Join_Df(Features_df, Power_Prices_df)

    # Incorporate Time Features
    time_features = Features_df.index.to_series().apply(Time_Features)
    time_features_df = pd.DataFrame(time_features.tolist(), index=Features_df.index,
                                    columns=['DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year', 'DayofMonth',
                                             'Week'])
    Features_df[['DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year', 'DayofMonth', 'Week']] = time_features_df
    Features_df['Settlement Period'] = Features_df.index.map(calculate_settlement_period)

    Features_df = Create_Lag(Features_df,price_rename)

    yesterday = datetime.today() - timedelta(days=1)
    yesterday = yesterday.strftime('%Y-%m-%d')

    Weather_Hist = Weather_Data_Historical(51.5074, -0.1278, "2022-01-01", yesterday)

    Features_df = Join_Df(Features_df,Weather_Hist)

    Features_df = add_bank_holiday_features(Features_df)

    Gas_Prices = (Get_Gas_Prices('EU.NG.NBP.HE.ASS.DAILY.GBP.MWh', "PRICE", "NBP_Price"))

    Features_df = Join_Df(Features_df, Gas_Prices)

    Features_df = Features_df.iloc[:,
                    [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 3]]

    return Features_df

# Function to calculate settlement period
def calculate_settlement_period(time):
    # Calculate the number of 30-minute intervals since 23:00
    settlement_period = ((time.hour * 60 + time.minute) // 30 + 3) % 48
    return settlement_period if settlement_period != 0 else 48

def Future_N2EX_Price_Lag(data,power_prices_curve,price_type,price_rename):
    Power_Prices = Get_Power_Prices(power_prices_curve, price_type, price_rename)
    Power_Prices = Power_Prices[-len(data):]
    Power_Prices = pd.DataFrame(Power_Prices)
    Power_Prices = Power_Prices.reset_index(drop=True)

    Future_Features_df = data.reset_index()
    Future_Features_df = pd.concat([Future_Features_df,Power_Prices],axis=1)
    Future_Features_df = Future_Features_df.set_index('Datetime')

    return Future_Features_df

def Future_Features(power_prices_curve,price_type,price_rename):
    # Future Features Dataframe that goes 2 weeks into future
    max_date_future = pd.to_datetime((datetime.today() + timedelta(weeks=2)).date())

    # Demand Data
    DA_demand_df2 = DA_Demand2()
    #DA_demand_df = DA_Demand()
    Two_Fourteen_Demand = Demand_Fourteen_DA()
    Future_Demand = pd.concat([DA_demand_df2,Two_Fourteen_Demand])
    Future_Demand = Future_Demand[Future_Demand.index <= max_date_future]
    Future_Demand_df = Future_Demand.iloc[:-1]

    # Wind Generation Data
    Wind_Forecast_df = Wind_Forecast()

    # Embedded Solar/Wind Generation Data
    Embedded_Forecast_df = Embedded_Forecast()

    # Join Dataframes together
    Future_Features_df = Join_Df(Future_Demand_df, Wind_Forecast_df)
    Future_Features_df = Join_Df(Future_Features_df, Embedded_Forecast_df)

    # Sorting Data in Wind, Solar, Embedded Generations
    Future_Features_df['Wind Generation'] = (
        Future_Features_df['Wind Generation'].fillna(Future_Features_df['Wind Generation'].shift(48))).ffill()
    Future_Features_df['Embedded Solar Generation'] = (Future_Features_df['Embedded Solar Generation'].fillna(
        Future_Features_df['Embedded Solar Generation'].shift(48))).ffill()
    Future_Features_df['Embedded Wind Generation'] = (Future_Features_df['Embedded Wind Generation'].fillna(
        Future_Features_df['Embedded Wind Generation'].shift(48))).ffill()

    # Calculate Total Wind Generation
    Future_Features_df['Wind Generation'] = Future_Features_df['Wind Generation'] + Future_Features_df[
        'Embedded Wind Generation']
    Future_Features_df = Future_Features_df.drop(columns={'Embedded Wind Generation'})

    # Incorporate Time Features
    time_features = Future_Features_df.index.to_series().apply(Time_Features)
    time_features_df = pd.DataFrame(time_features.tolist(), index=Future_Features_df.index,
                                    columns=['DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year', 'DayofMonth',
                                             'Week'])
    Future_Features_df[['DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year', 'DayofMonth', 'Week']] = time_features_df
    Future_Features_df['Settlement Period'] = Future_Features_df.index.map(calculate_settlement_period)

    Future_Features_df = Future_N2EX_Price_Lag(Future_Features_df,power_prices_curve,price_type,price_rename)

    Weather_Forecast_df2 = Weather_Data_Forecast(51.5074, -0.1278)

    Future_Features_df = Join_Df(Future_Features_df,Weather_Forecast_df2)

    Future_Features_df = add_bank_holiday_features(Future_Features_df)

    Gas_Prices = Get_Gas_Future_Prices("NG.9000_CEN_NBP_DAILY_2_WEEK","PRICE","NBP_Price")

    Future_Features_df = Join_Df(Future_Features_df, Gas_Prices)

    Future_Features_df = Future_Features_df.iloc[:,
                         [2, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]]

    return Future_Features_df

if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"
    Imb_Zema_Curve = "EU.EL.ALL.ELEXON.SBP.SPOT"
    APX_Zema_Curve = "EU.EL.UK.APX.RPD.FD"


    #N2EX_Features = Create_Features(N2EX_Zema_Curve,"PRICE","N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    #N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    #N2EX_Features = N2EX_Features.set_index('Datetime')
    #N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    #print(N2EX_Features, N2EX_Features.columns)


    #Imb_Features = Create_Features(Imb_Zema_Curve,"DIV_PRICE", "Imbalance Price")
    #Imb_Features.to_csv('IMB_Features.csv')

    #APX_Features = Create_Features(APX_Zema_Curve,"PRICE", "APX Price")

    #Future_Features_df = Future_Features(Imb_Zema_Curve,'DIV_PRICE','2_week_lag')
    #Future_Features_df.to_csv('IMB_FutFeatures.csv')

    #Future_Features_df = pd.read_csv('FutFeats.csv')
    #Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    #Future_Features_df.index = pd.to_datetime(Future_Features_df.index)
    #print(Future_Features_df)












































