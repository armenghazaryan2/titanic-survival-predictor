"""Predict from the command line.

python -m titanic.predict --sex female --pclass 1 --age 30 --fare 80
python -m titanic.predict --csv passengers.csv
"""
import argparse

import joblib
import pandas as pd

from .features import RAW
from .train import ROOT


def predict(frame, model=None):
    if model is None:
        path = ROOT / "models" / "titanic.joblib"
        if not path.exists():
            raise SystemExit("No model yet. Run first: python -m titanic.train")
        model = joblib.load(path)
    chance = model.predict_proba(frame[RAW])[:, 1]
    return pd.DataFrame({"chance": chance.round(3), "survived": model.predict(frame[RAW])}, index=frame.index)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--sex", choices=["male", "female"], default="male")
    p.add_argument("--pclass", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--age", type=float)
    p.add_argument("--fare", type=float)
    p.add_argument("--sibsp", type=int, default=0)
    p.add_argument("--parch", type=int, default=0)
    p.add_argument("--embarked", choices=["S", "C", "Q"], default="S")
    p.add_argument("--title", default=None, help="Mr, Mrs, Miss or Master")
    a = p.parse_args()
    if a.csv:
        frame = pd.read_csv(a.csv)
    else:
        title = a.title or ("Mr" if a.sex == "male" else "Mrs")
        frame = pd.DataFrame([{"Pclass": a.pclass, "Name": f"Passenger, {title}. Example", "Sex": a.sex,
                               "Age": a.age, "SibSp": a.sibsp, "Parch": a.parch, "Fare": a.fare,
                               "Cabin": None, "Embarked": a.embarked}])
        frame["Age"], frame["Fare"] = frame["Age"].astype(float), frame["Fare"].astype(float)
    print(predict(frame).to_string())


if __name__ == "__main__":
    main()
