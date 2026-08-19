# from Data import X
import numpy as np
import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def inspect_data(df):
    print("-"*30,"Dataset Shape","-"*30)
    print(df.shape)
    print("-"*30,"Columns Names","-"*30)
    print(df.columns)
    print("-"*30,"First 5 Rows","-"*30)
    print(df.head())
    print("-" * 30, "Dataset Information", "-" * 30)
    df.info()
    print("-" * 30, "Statistics", "-" * 30)
    print(df.describe())

def handle_missing_values(df,column_target):
    df = df.copy()
    df = df.dropna(subset=[column_target])
    for col_name in df.columns:
        if not df[col_name].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(df[col_name]):
            mean = df[col_name].mean()
            df[col_name] = df[col_name].fillna(mean)
        else:
            mode = df[col_name].mode()
            df[col_name] = df[col_name].fillna(mode.iloc[0])
    return df

def split_features_target(df,target_column):
    y = df[target_column].to_numpy()
    df_features = df.drop(target_column,axis=1)
    columns_to_drop = [ ]
    for col_name in df_features.columns:
        if not pd.api.types.is_numeric_dtype(df_features[col_name]):
            columns_to_drop.append(col_name)
    df_features = df_features.drop(columns=columns_to_drop)
    X = df_features.to_numpy()
    return X,y

def feature_scaling(X):
    mean = np.mean(X,axis=0)
    std = np.std(X,axis=0)
    std[std==0] = 1
    X_scaled = (X - mean) / std
    return X_scaled ,mean ,std

def new_sample_scaling(sample,mean,std):
    sample_scaled = (sample - mean) / std
    return sample_scaled
