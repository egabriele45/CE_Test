# -*- coding: utf-8 -*-
"""
Created on Thu Feb 15 15:42:02 2024

@author: gabriele
"""

import json, requests, subprocess, pandas as pd
import urllib3

def get_token():
    global jsonOutput
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    authOutput = subprocess.Popen(["C:\\Users\\gabriele\\OneDrive - Centrica\\Documents\\Modelling\\Python API\\Endur_Zema_DG\\CentricaOAuthBridgeForIWA.exe", "bf0b06a4-7675-43d4-b998-7ae8ea7700a8", "https://login.microsoftonline.com/a603898f-7de2-45ba-b67d-d35fb519b2cf", "openid", "WBI"], stdout=subprocess.PIPE).communicate()[0]
    jsonOutput = json.loads(authOutput.replace(b"\\", b"\\\\"), strict=False)
    jsonOutput = jsonOutput['Token']
    return jsonOutput

def get_data(token, curve_name, start_date, end_date):
    global response
    global type
    id_token = 'Bearer ' + token
    api_call_headers = {'Authorization': id_token}
    mapping_table = pd.read_csv('Zema_Data_Group_Mapping.csv')
    groups = mapping_table['Curve Group'][mapping_table['Curve']==curve_name].iloc[0]
    type = mapping_table['Data Type'][mapping_table['Curve'] == curve_name].iloc[0]
    test_api_url = f'https://centrica.zemacloud.com/datadirect/api/v1/curve/data/groups/{groups}/curves/{curve_name}?startDate={start_date}&endDate={end_date}'
    response = requests.get(test_api_url, headers=api_call_headers, verify=False, proxies={"https": "http://127.0.0.1:9000"})
    response = response.text
    return response

def data_extract(response):
    global df_response
    response = json.loads(response)
    response = response['data']
    df_response = pd.DataFrame(response)
    for not_needed in ('group','dateModified','arrivalStatus','granularity','contractGranularity'):
        try:
            df_response = df_response.drop(columns={not_needed})
        except:
            ""
    df_response = df_response.iloc[:,[0,1,4,5,2,3]]
    df_response = df_response[df_response['type'] == 'LAST']
    df_response = df_response.rename(columns={'oprDate': 'Date', 'value': 'Close'})
    df_response.index = df_response['Date']
    df_response = df_response.iloc[:, [5]]
    return df_response

if __name__ == '__main__':
    get_token()
    #Time Series
    response = get_data(jsonOutput,"BB.SP500_INDEX","2010-01-01","2024-07-15")
    df_response = data_extract(response)
    print(df_response)