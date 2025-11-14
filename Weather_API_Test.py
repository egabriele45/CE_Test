import requests
import pandas as pd
from datetime import datetime, timedelta, date
import json
import matplotlib.pyplot as plt

# Coordinates for London
location = (51.5085, -0.1257)

# Function to fetch historical weather data
def fetch_historical_weather_data(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "wind_speed_10m,cloudcover,precipitation,shortwave_radiation,weather_code,relative_humidity_2m",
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
        "hourly": "wind_speed_10m,cloudcover,precipitation,shortwave_radiation,weather_code,relative_humidity_2m",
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

#print(fetch_historical_weather_data(51.5074, -0.1278, "2022-01-01","2025-06-01"))
#print(Weather_Data_Forecast(51.5074, -0.1278))

"""
#yesterday = datetime.today() - timedelta(days=1)
#yesterday = yesterday.strftime('%Y-%m-%d')

#a=fetch_historical_weather_data(51.5074, -0.1278, "2022-01-01", yesterday)
#print(a)

def get_historical_carbon_intensity(start="2025-05-29", end=None):
    if end is None:
        end = datetime.today().strftime('%Y-%m-%d')
    url = f"https://api.carbonintensity.org.uk/intensity/{start}/{end}"
    response = requests.get(url,verify=False, proxies={"https": "http://127.0.0.1:9000"})
    data = response.json()
    df = pd.DataFrame(data['data'])
    df['from'] = pd.to_datetime(df['from'])
    df.set_index('from', inplace=True)
    return df


generation_df = get_historical_carbon_intensity()
print(generation_df)
"""


def get_forecasted_carbon_intensity():
    url = "https://api.carbonintensity.org.uk/intensity/2025-06-04T00:00Z"
    response = requests.get(url, verify=False, proxies={"https": "http://127.0.0.1:9000"})

    data = response.json()
    print(data)
    records = data['data']
    df = pd.DataFrame(records)
    df['datetime'] = pd.to_datetime(df['from'])
    df.set_index('datetime', inplace=True)
    df = df[['intensity']]
    df.columns = ['forecast_intensity']
    return df


print(get_forecasted_carbon_intensity())


