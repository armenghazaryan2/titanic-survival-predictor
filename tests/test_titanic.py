import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from titanic import data
from titanic.features import TitleAgeImputer, build, make_features, title_of
from titanic.predict import predict


@pytest.fixture(scope="module")
def parts():
    return data.split(data.load())


@pytest.fixture(scope="module")
def model(parts):
    return build(LogisticRegression(max_iter=5000)).fit(parts[0], parts[2])


def test_data_is_the_expected_file(tmp_path):
    df = data.load()
    assert df.shape == (891, 12) and df["PassengerId"].is_unique
    bad = tmp_path / "x.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        data.load(bad)


def test_split_is_reproducible_and_separate(parts):
    x_train, x_test, y_train, y_test = parts
    assert not set(x_train["PassengerId"]) & set(x_test["PassengerId"])
    assert len(x_train) + len(x_test) == 891
    assert abs(y_train.mean() - y_test.mean()) < .01
    assert data.split(data.load())[1].equals(x_test)
    assert "Survived" not in x_train


@pytest.mark.parametrize("name,title", [
    ("Braund, Mr. Owen Harris", "Mr"), ("Sagesser, Mlle. Emma", "Miss"),
    ("Minahan, Dr. William Edward", "Rare"),
    ("Byles, Rev. Thomas", "Rare"), ("no comma", "Rare"), (None, "Rare")])
def test_titles(name, title):
    assert title_of(name) == title


def test_features_use_one_row_at_a_time(parts):
    """A passenger's features must not depend on the other passengers."""
    x = parts[0].head(30)
    alone = pd.concat([make_features(x.iloc[[i]]) for i in range(len(x))])
    pd.testing.assert_frame_equal(make_features(x), alone)


def test_age_is_learned_from_training_rows_only(parts):
    x_train, x_test = make_features(parts[0]), make_features(parts[1])
    imputer = TitleAgeImputer().fit(x_train)
    changed = x_test.copy()
    changed["Age"] = changed["Age"].where(changed["Age"].isna(), 99.0)
    gaps = x_test["Age"].isna()
    a, b = imputer.transform(x_test)["Age"][gaps], imputer.transform(changed)["Age"][gaps]
    assert gaps.any() and a.equals(b) and not a.isna().any()
    masters = x_train[x_train.Title == "Master"]["Age"].median()
    assert imputer.by_title_["Master"] == masters < 15


def test_pipeline_handles_missing_and_unknown_values(model, parts):
    x = parts[1].head(5).copy()
    x[["Age", "Fare"]] = np.nan
    x["Embarked"] = "Mars"
    out = predict(x, model)
    assert out["chance"].between(0, 1).all()
    with pytest.raises(ValueError):
        make_features(x.drop(columns="Sex"))


def test_model_is_better_than_the_one_rule_baseline(model, parts):
    _, x_test, _, y_test = parts
    assert model.score(x_test, y_test) > .74


def test_id_and_ticket_are_not_used(model, parts):
    x = parts[1].copy()
    before = model.predict_proba(x)
    x["PassengerId"], x["Ticket"] = 0, "same"
    assert np.array_equal(before, model.predict_proba(x))
