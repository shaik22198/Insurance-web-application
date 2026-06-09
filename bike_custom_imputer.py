import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CityRiskScoreImputer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        X = X.copy()

        # Store city-wise mean risk scores
        self.city_means_ = (
            X.groupby('city')['city_risk_score']
             .mean()
        )

        # Fallback median
        self.global_median_ = X['city_risk_score'].median()

        return self

    def transform(self, X):

        X = X.copy()

        city_fill_values = X['city'].map(self.city_means_)

        X['city_risk_score'] = X['city_risk_score'].fillna(
            city_fill_values
        )

        X['city_risk_score'] = X['city_risk_score'].fillna(
            self.global_median_
        )

        return X