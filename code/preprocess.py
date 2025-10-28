import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def load_csv(path):
    return pd.read_csv(path)

def create_lag_features(df, group_col, target_col, lags=(1,2,3)):
    df = df.sort_values(by=[group_col, 'date'])
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df.groupby(group_col)[target_col].shift(lag)
    return df

def create_rolling_features(df, group_col, col, window=4):
    df = df.sort_values(by=[group_col, 'date'])
    df[f'{col}_roll_{window}'] = df.groupby(group_col)[col].rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
    return df

def define_outbreak(df, group_col, cases_col='cases', percentile=90):
    # binary target: 1 if cases > regional percentile threshold
    thresholds = df.groupby(group_col)[cases_col].quantile(percentile/100.0).rename('threshold')
    df = df.join(thresholds, on=group_col)
    df['outbreak'] = (df[cases_col] > df['threshold']).astype(int)
    df = df.drop(columns=['threshold'])
    return df

def build_preprocessor(numeric_cols, categorical_cols, numeric_imputer_strategy='mean'):
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy=numeric_imputer_strategy)),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numeric_cols),
        ('cat', cat_pipeline, categorical_cols)
    ])
    return preprocessor

def cluster_regions(df, features, n_clusters=4, random_state=42):
    # cluster on provided features; returns labels and fitted kmeans
    X = df[features].copy()
    X = X.fillna(X.mean())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(Xs)
    return labels, kmeans, scaler