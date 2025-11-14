# -*- coding: utf-8 -*-
"""
Created on Thu Feb 15 15:42:02 2024

@author: gabriele
"""

import json, requests, subprocess, pandas as pd

from requests.packages import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

authOutput = subprocess.Popen(["C:\\Users\\gabriele\\OneDrive - Centrica\\Documents\\Modelling\\Python API\\Endur_Zema_DG\\CentricaOAuthBridgeForIWA.exe", "bf0b06a4-7675-43d4-b998-7ae8ea7700a8", "https://login.microsoftonline.com/a603898f-7de2-45ba-b67d-d35fb519b2cf", "openid", "I"], stdout=subprocess.PIPE).communicate()[0]

jsonOutput = json.loads(authOutput.replace(b"\\", b"\\\\"), strict=False)

jsonOutput = jsonOutput['Token']

# test_api_url = 'https://centrica-uat.zemacloud.com/datadirect/api/v1/curve/groups'
test_api_url = 'https://centrica-uat.zemacloud.com/datadirect/api/v1/curve/data/groups/Centrica_ESH/curves/PW.226_CE_ESH_BGR_UK_POWER_BASELOAD_GBP_MWH.MARKET_PROFILED.M.OFFER?startDate=2024-02-07&endDate=2024-02-07'
id_token = 'Bearer ' + jsonOutput
api_call_headers = {'Authorization': id_token}
response = requests.get(test_api_url, headers=api_call_headers, verify=False, proxies={"https": "http://127.0.0.1:9000"})
response = response.text
response = json.loads(response)
response = response['data']
df_response = pd.DataFrame(response)
df_response = df_response.drop(columns=['group','oprDate','type','dateModified','updatedBy','arrivalStatus','contractGranularity','contractStart','contractEnd'])
print(df_response)
print(df_response.columns)
print(df_response.dtypes)