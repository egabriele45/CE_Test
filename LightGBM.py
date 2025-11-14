import pandas as pd, numpy as np
import lightgbm as lgb

from sklearn.metrics import mean_squared_error
from Power_Features import Create_Features, Future_Features
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression

import sys
sys.path.append(r'C:\Users\gabriele\OneDrive - Centrica\Documents\Modelling\Portfolio')

import warnings
warnings.simplefilter("ignore")

def feature_scores(X ,y, features):
    scores = mutual_info_regression(X, y, discrete_features=features)
    scores = pd.Series(scores, name="Scores", index=X.columns)
    scores = scores.sort_values(ascending=False)
    return scores

def Mutual_Information_Score(X,Y):
    X = X.astype(int)
    X1 = X.copy()
    for colname in X1:
        X1[colname], _ = X1[colname].factorize()

    features = X1.dtypes == int()

    scores = feature_scores(X, Y, features)
    print(f"\nMutual Information Scores")
    print(scores)

    scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Score")
    plt.show()

    return scores


def Light_GBM_Base(data, Price_Column_Name, dataset_size_days, train_test_split_ratio, future_features):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X = data.drop(columns={Price_Column_Name})
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, Y_train = X[:split_index], Y[:split_index]
    X_test, Y_test = X[split_index:], Y[split_index:]

    # Create LightGBM datasets
    lgb_train = lgb.Dataset(X_train, Y_train)
    lgb_eval = lgb.Dataset(X_test, Y_test, reference=lgb_train)

    # Want higher num_leaves for better fitting
    # Model configuration
    params = {"verbosity": -1,"boosting_type": "gbdt","objective": "regression","metric": {"l2", "l1"}}

    # Train the model
    gbm = lgb.train(params, lgb_train, num_boost_round=20, valid_sets=lgb_eval,
                    callbacks=[lgb.early_stopping(stopping_rounds=5)])

    # Predict prices
    y_pred = gbm.predict(X_test, num_iteration=gbm.best_iteration)

    # Evaluate model performance
    rmse_test = mean_squared_error(Y_test, y_pred) ** 0.5
    print(f"\nLight GBM Base Model:")
    print(f"RMSE of prediction is: {rmse_test:.4f}")

    Predictions_df = pd.DataFrame({'Predictions': y_pred}, index=Y_test.index)

    # Predict prices
    Forecast_Prices = gbm.predict(future_features, num_iteration=gbm.best_iteration)
    Forecast_df = pd.DataFrame({'DateTime': future_features.index, 'Forecast_Prices': Forecast_Prices})
    Forecast_df = Forecast_df.set_index('DateTime')

    plt.figure(figsize=(16, 8))
    plt.title(f'Light GBM Model Forecast Prices for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Y_test)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Forecast_df['Forecast_Prices'])
    plt.legend([f'Recent Actual {Price_Column_Name}', 'Testing Set', f'Forecast {Price_Column_Name}'],
               loc='lower right')
    plt.show()

    return Forecast_df

def Light_GBM_IMP(data, future_features, Price_Column_Name, dataset_size_days, train_test_split_ratio, num_leaves,max_depth, learn_rate, feature_fraction, top_n_features):

    size = dataset_size_days * 48

    Y = data[Price_Column_Name][-size:]
    X_input = data.drop(columns={Price_Column_Name})
    X_input = X_input.iloc[-size:]

    scores = Mutual_Information_Score(X_input, Y)
    # Select the same top N features used during training
    scores_top_n = np.array(scores.index[:top_n_features])
    X = data[scores_top_n]
    X = X.iloc[-size:]

    total_samples = len(X)
    split_index = int(train_test_split_ratio * total_samples)

    X_train, Y_train = X[:split_index], Y[:split_index]
    X_test, Y_test = X[split_index:], Y[split_index:]

    # Create LightGBM datasets
    lgb_train = lgb.Dataset(X_train, Y_train)
    lgb_eval = lgb.Dataset(X_test, Y_test, reference=lgb_train)

    # Want higher num_leaves for better fitting
    # Model configuration
    params = {"verbosity":-1,"boosting_type": "gbdt","objective": "regression","metric": {"l2", "l1"},
              "num_leaves": num_leaves, "learning_rate": learn_rate, "feature_fraction": feature_fraction,
            "verbose": 0,"max_depth": max_depth}

    # Train the model
    gbm = lgb.train(params, lgb_train, num_boost_round=100, valid_sets=lgb_eval,
                    callbacks=[lgb.early_stopping(stopping_rounds=100)])

    # Predict prices
    y_pred = gbm.predict(X_test, num_iteration=gbm.best_iteration)

    # Evaluate model performance
    rmse_test = mean_squared_error(Y_test, y_pred) ** 0.5
    print(f"\nLight GBM Base Model:")
    print(f"RMSE of prediction is: {rmse_test:.4f}")

    Predictions_df = pd.DataFrame({'Predictions': y_pred}, index=Y_test.index)

    future_features = future_features[scores_top_n]

    # Predict prices
    Forecast_Prices = gbm.predict(future_features, num_iteration=gbm.best_iteration)
    Forecast_df = pd.DataFrame({'DateTime': future_features.index , 'Forecast_Prices':Forecast_Prices})
    Forecast_df = Forecast_df.set_index('DateTime')

    plt.figure(figsize=(16, 8))
    plt.title(f'Light GBM Model Forecast Prices for {Price_Column_Name}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{Price_Column_Name} (£/MWh)', fontsize=18)
    plt.plot(Y_test)
    plt.plot(Predictions_df['Predictions'])
    plt.plot(Forecast_df['Forecast_Prices'])
    plt.legend([f'Recent Actual {Price_Column_Name}', 'Testing Set', f'Forecast {Price_Column_Name}'], loc='lower right')
    plt.show()

    return Forecast_df

if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"

    #N2EX_Features = Create_Features(N2EX_Zema_Curve,"PRICE","N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')
    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    #Future_Features_df = Future_Features(power_prices_curve, price_type, price_rename)
    #Future_Features_df.to_csv('FutFeat.csv')
    Future_Features_df = pd.read_csv('FutFeat.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    #Light_GBM_Base(N2EX_Features,'N2EX Price',500,0.9, Future_Features_df)
    Light_GBM_IMP(N2EX_Features, Future_Features_df,'N2EX Price', 800, 0.95, 40,8,0.15,0.7,13)


