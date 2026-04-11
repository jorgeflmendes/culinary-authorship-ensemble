"""Classical machine learning trainers."""

import lightgbm as lgb
from sklearn.svm import SVC

from ..config import Config

def train_lgbm(X, y, params):
    model = lgb.LGBMClassifier(
        **params, random_state=Config.RANDOM_STATE, verbosity=-1
    )
    return model.fit(X, y)

def train_svm_rbf(X, y, params):
    model = SVC(**params, random_state=Config.RANDOM_STATE)
    return model.fit(X, y)

