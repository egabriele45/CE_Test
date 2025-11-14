import requests
import pandas as pd
from datetime import date, datetime


def fetch_data(ZemaName, StartValue, EndValue, ref_source):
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
        "startDate": StartValue,
        "endDate": EndValue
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

    return df


if __name__ == '__main__':

    HU_RS = fetch_data("EU.EL.JAO.HU.RS.FD","2021-12-31","2025-09-06","PRICE")
    print(HU_RS)
    #HU_RS.to_csv('HU_RS.csv')
    RS_HU = fetch_data("EU.EL.JAO.RS.HU.FD","2021-12-31","2025-09-06","PRICE")
    print(RS_HU)
    #RS_HU.to_csv('RS_HU.csv')
