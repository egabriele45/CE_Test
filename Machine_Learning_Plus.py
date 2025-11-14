import pandas as pd
import numpy as np
import warnings

import matplotlib.pyplot as plt
from Power_Features import Create_Features, Future_Features

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn import tree
from sklearn.inspection import PartialDependenceDisplay

import graphviz, os, shap

import eli5
from eli5.sklearn import PermutationImportance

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
    #print(f"\nMutual Information Scores")

    scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Score")
    plt.show()
    return scores

def Model_Weights(data,Price_Column_Name):

    X = data.drop(columns={Price_Column_Name})
    Y = data[[Price_Column_Name]]
    x_train, x_test, y_train, y_test = train_test_split(X,Y, random_state=0)
    my_model = RandomForestRegressor(n_estimators=100, random_state=1).fit(x_train,y_train)

    # Values at the top matter most and at bottom are least import features
    # +- value afterwards indicates how performance vaired from one-reshuffling to next
    perm = PermutationImportance(my_model, random_state=1).fit(x_test, y_test)
    weights_html = eli5.show_weights(perm, feature_names=x_test.columns.tolist()).data
    weights_df = pd.read_html(weights_html)[0]
    return weights_df

def Feature_Dependency(data,Price_Column_Name,features,feature1,feature2):

    X = data.drop(columns={Price_Column_Name})
    Y = data[[Price_Column_Name]]
    x_train, x_test, y_train, y_test = train_test_split(X, Y, random_state=0)
    my_model = (DecisionTreeRegressor(random_state=0, max_depth=5, min_samples_split=5)
                .fit(x_train, y_train))

    os.environ["PATH"] += os.pathsep + 'C:/Program Files/Graphviz/bin/'

    tree_graph = tree.export_graphviz(my_model, out_file=None, feature_names=X.columns.to_list())
    graph = (graphviz.Source(tree_graph))

    # Price Dependence Plot, y-axis is change in prediction from what would be predicted
    # If flat line we see that feature doesn't have much affect on price, positively sloped line
    # means there is correlation and negative vice versa
    # If there is a peak then that is the point at which price is most likely to be predicted
    for feature in features:
        disp1 = PartialDependenceDisplay.from_estimator(my_model, x_train, [feature])
        plt.show()

    # 2D Dependency plot to show dependency on multiple featues, e.g. Demand and Generation, look for yellow
    # which is for levels of prices for certain levels of features
    fig, ax = plt.subplots(figsize=(8, 6))
    f_names = [(feature1, feature2)]
    disp4 = PartialDependenceDisplay.from_estimator(my_model, x_train, f_names, ax=ax)
    plt.show()

def Shap_Values_Plot(data, Price_Column_Name):

    X = data.drop(columns={Price_Column_Name})
    Y = data[[Price_Column_Name]]
    x_train, x_test, y_train, y_test = train_test_split(X, Y, random_state=0)
    my_model = (RandomForestRegressor(random_state=0, max_depth=5, min_samples_split=5)
                .fit(x_train, y_train))

    # Predict price for a single row or for single feature inputs. e.g if generation = 20000, demand 15000
    row_to_show = 5
    data_for_prediction = x_test.iloc[row_to_show]
    data_for_prediction_array = data_for_prediction.values.reshape(1, -1)
    my_model.predict(data_for_prediction_array)

    # If using RandomForestClassifier then use this to predict probability of situation being yes
    #prob = my_model.predict_proba(data_for_prediction_array)

    explainer = shap.TreeExplainer(my_model)
    shap_values1 = explainer.shap_values(data_for_prediction)
    # shap_values is list of 2 arrays, first is values for negative outcome and 2nd is of SHAP values for positive outcome

    shap.initjs()
    html_object = shap.force_plot(explainer.expected_value, shap_values1, data_for_prediction)

    shap_values2 = explainer.shap_values(x_test)
    shap.summary_plot(shap_values2, x_test)

if __name__ == '__main__':

    N2EX_Zema_Curve = "EU.EL.GB.N2EX.HH.DA"
    Imb_Zema_Curve = "EU.EL.ALL.ELEXON.SBP.SPOT"
    APX_Zema_Curve = "EU.EL.UK.APX.RPD.FD"

    #Imb_Features = Create_Features(Imb_Zema_Curve, "DIV_PRICE", "Imbalance Price")
    #APX_Features = Create_Features(APX_Zema_Curve, "PRICE", "APX Price")

    #N2EX_Features = Create_Features(N2EX_Zema_Curve, "PRICE", "N2EX Price")
    #N2EX_Features.to_csv('N2EXFeatures.csv')

    N2EX_Features = pd.read_csv('N2EXFeatures.csv')
    N2EX_Features = N2EX_Features.set_index('Datetime')
    N2EX_Features.index = pd.to_datetime(N2EX_Features.index)

    #Future_Features_df = Future_Features(N2EX_Zema_Curve,'PRICE','2_week_lag')
    #Future_Features_df.to_csv('FutFeat.csv')
    Future_Features_df = pd.read_csv('FutFeat.csv')
    Future_Features_df = Future_Features_df.set_index(Future_Features_df.columns[0])
    Future_Features_df.index = pd.to_datetime(Future_Features_df.index)

    features = ['Embedded Solar Generation', 'National Demand', 'Wind Generation',
       'Temperature', 'DayofYear', 'Dayofweek', 'Quarter', 'Month', 'Year',
       'DayofMonth', 'Week', 'Settlement Period', '2_week_lag']

    #Weights_df = Model_Weights(N2EX_Features, 'N2EX Price')
    #print(Weights_df)

    #Mutual_Information_Score(N2EX_Features.drop(columns='N2EX Price'),N2EX_Features['N2EX Price'])


    #Feature_Dependency(N2EX_Features,'N2EX Price',features,'Settlement Period','2_week_lag')

    Shap_Values_Plot(N2EX_Features,'N2EX Price')












