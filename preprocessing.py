import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        cols_to_drop = [c for c in ['Year', 'RowNumber', 'CustomerId', 'Surname'] if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1e-5)
        df['ProductDensity'] = df['NumOfProducts'] / (df['Tenure'] + 1)
        df['EngagementProduct'] = df['IsActiveMember'] * df['NumOfProducts']
        df['TenureByAge'] = df['Tenure'] / (df['Age'] + 1e-5)
        df['AgeTenureProduct'] = df['Age'] * df['Tenure']
        return df

def build_preprocessor():
    num_features = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
        'EstimatedSalary', 'BalanceSalaryRatio', 'ProductDensity',
        'EngagementProduct', 'TenureByAge', 'AgeTenureProduct'
    ]
    cat_features = ['Geography', 'Gender']
    pass_features = ['HasCrCard', 'IsActiveMember']

    col_transformer = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_features),
            ('pass', 'passthrough', pass_features)
        ]
    )
    return Pipeline(steps=[
        ('feature_engineering', ChurnFeatureEngineer()),
        ('preprocessing', col_transformer)
    ])
