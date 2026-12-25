"""Feature engineering and preprocessing.

Leakage rule: every value that is learned from data (medians, categories,
means) is learned inside the scikit-learn pipeline, so only from the training
rows of each fold. `make_features` itself looks at one passenger at a time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
NUMERIC = ["Age", "LogFare", "FamilySize", "AgeMissing", "HasCabin"]
CATEGORICAL = ["Pclass", "Sex", "Embarked", "Title", "FamilyType"]

TITLES = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
          "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def title_of(name):
    """'Braund, Mr. Owen Harris' -> 'Mr'. Rare titles become 'Rare'."""
    try:
        title = name.split(",")[1].split(".")[0].strip()
    except (AttributeError, IndexError):
        return "Rare"
    return TITLES.get(title, "Rare")


def make_features(raw):
    missing = [c for c in RAW if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    family = raw["SibSp"] + raw["Parch"] + 1
    return pd.DataFrame({
        "Age": raw["Age"].astype(float),
        "LogFare": np.log1p(raw["Fare"].astype(float)),
        "FamilySize": family.astype(float),
        "AgeMissing": raw["Age"].isna().astype(float),
        "HasCabin": raw["Cabin"].notna().astype(float),
        "Pclass": raw["Pclass"].astype(str),
        "Sex": raw["Sex"],
        "Embarked": raw["Embarked"],
        "Title": raw["Name"].map(title_of),
        "FamilyType": np.select([family == 1, family <= 4], ["alone", "small"], "large"),
    }, index=raw.index)


class TitleAgeImputer(BaseEstimator, TransformerMixin):
    """Fill a missing age with the median age of the same title.

    'Master' was used for boys, so their median is about 4 years, while the
    overall median is about 28. The medians come from training rows only.
    """

    def fit(self, x, y=None):
        self.overall_ = float(x["Age"].median())
        self.by_title_ = x.groupby("Title")["Age"].median().dropna().to_dict()
        return self

    def transform(self, x):
        x = x.copy()
        fill = x["Title"].map(self.by_title_).fillna(self.overall_)
        x["Age"] = x["Age"].fillna(fill)
        return x


class FeatureMaker(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, x):
        return make_features(x)


def build(model):
    """Raw passenger rows in, prediction out: one object with every step."""
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("features", FeatureMaker()),
        ("age", TitleAgeImputer()),
        ("encode", ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
                                     verbose_feature_names_out=False)),
        ("model", model),
    ])
