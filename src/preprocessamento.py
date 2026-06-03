import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def carregar_dados(caminho_train, caminho_test):
    train_df = pd.read_csv(caminho_train)
    test_df = pd.read_csv(caminho_test)
    return train_df, test_df

def separar_features_target(train_df):
    X = train_df.drop(columns=['team_name', 'winner'])
    y = train_df['winner']
    return X, y

def preparar_teste(test_df):
    X_test = test_df.drop(columns=['team_name'])
    return X_test

def codificar_categorias(X, X_test):
    label_encoders = {}
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        X_test[col] = le.transform(X_test[col])
        label_encoders[col] = le
    
    return X, X_test, label_encoders

def padronizar_dados(X, X_test):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)
    return X_scaled, X_test_scaled, scaler