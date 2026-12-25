"""Load the data, check it, and split it."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
SHA256 = "4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7"
PATH = Path(__file__).resolve().parent.parent / "data" / "titanic.csv"
TARGET = "Survived"
SEED = 42


def load(path=PATH):
    """Read the CSV. Download it first if it is missing, and verify it."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as reply:
            path.write_bytes(reply.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the expected file")
    return pd.read_csv(path)


def split(df, test_size=0.2):
    """Same class balance in both parts. The test part is used only once."""
    x, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(x, y, test_size=test_size, stratify=y, random_state=SEED)
