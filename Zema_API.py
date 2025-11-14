# -*- coding: utf-8 -*-
"""
Created on Thu Feb 15 15:42:02 2024

@author: gabriele
"""

from requests_negotiate_sspi import HttpNegotiateAuth
import json, requests, subprocess, pandas as pd
from requests.packages import urllib3
from datetime import timedelta, date

def get_token():
    global jsonOutput
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    authOutput = subprocess.Popen(["C:\\Users\\gabriele\\OneDrive - Centrica\\Documents\\Modelling\\Python API\\Endur_Zema_DG\\CentricaOAuthBridgeForIWA.exe", "bf0b06a4-7675-43d4-b998-7ae8ea7700a8", "https://login.microsoftonline.com/a603898f-7de2-45ba-b67d-d35fb519b2cf", "openid", "WGBI"], stdout=subprocess.PIPE).communicate()[0]
    jsonOutput = json.loads(authOutput.replace(b"\\", b"\\\\"), strict=False)
    jsonOutput = jsonOutput['Token']
    return jsonOutput

def get_data(token, curve_name, start_date, end_date):
    global response
    global type
    id_token = 'Bearer ' + token
    api_call_headers = {'Authorization': id_token}
    mapping_table = pd.read_csv(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio\Zema_Data_Group_Mapping.csv')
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
    if type == 'Time Series':
            df_response = df_response.iloc[:,[0,1,4,5,2,3]]
            df_response = df_response[df_response['type'] == 'MID']
    elif type == 'Options':
        try:
            df_response = df_response[df_response['type'] == 'VOLSTAR']
        except:
            ""
        for not_needed1 in ('updatedBy','contractMonth2','contractYear2','contractStart2','contractEnd2','oprHour','oprMinute','updatedBy'):
            try:
                df_response = df_response.drop(columns=[not_needed1])
            except:
                ""
    elif type == 'Futures':
        for not_needed2 in ('DATAUSED','DIFF','Expiry Date','oprMinute','oprHour','updatedBy'):
            try:
                df_response = df_response[df_response['type'] != not_needed2]
            except:
                ""
    return df_response

if __name__ == '__main__':
    jsonOutput = get_token()
    #Time Series
    RS_HU = get_data(jsonOutput,"EU.EL.JAO.HU.RS.FD","2022-01-01","2025-08-18")
    HU_RS = get_data(jsonOutput,"EU.EL.JAO.RS.HU.FD","2022-01-01","2025-08-18")
    RS_HU = data_extract(RS_HU)
    print(RS_HU)
    HU_RS = data_extract(HU_RS)
    print(HU_RS)

    """
    #df_response.to_csv('TimeSeries.csv')
    #Options
    get_data(jsonOutput,'OPT.17_VANILLA_VOL_EUA_CO2_OPTION.MARKET_DERIVED.MID',"2024-05-01","2024-05-14")
    data_extract(response)
    #df_response.to_csv('Options.csv')
    #Futures
    get_data(jsonOutput, 'EU.NG.NBP.HE.ASS.M', "2024-05-01", "2024-05-14")
    data_extract(response)
    #df_response.to_csv('Futures.csv')
    """

