# Titanic Survival Predictor

A complete, small machine learning project: from the raw passenger list to a
tested model that predicts who survived the Titanic.

![Survival by class and sex](results/figures/class_and_sex.png)

## Result

Measured once, on 179 passengers the model never saw:

| | Model | Simple rule: "women survive" |
|---|---|---|
| Accuracy | **81.6%** (95% interval 76.0% to 87.2%) | 77.7% |
| ROC AUC | 0.837 | |
| Precision / Recall / F1 | 78.1% / 72.5% / 0.752 | |

The model is about 4 points better than one simple rule. The test set is small,
so this lead is not certain. I did not submit to Kaggle and have no Kaggle score.

## Model comparison

Cross-validation on the 712 training passengers:

| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Majority class | 0.617 | 0.000 | 0.500 |
| Rule: women survive | 0.789 | 0.714 | 0.770 |
| Logistic Regression, tuned | 0.822 | 0.762 | 0.879 |
| Random Forest, tuned | 0.832 | 0.762 | 0.881 |
| **Gradient Boosting, tuned** | **0.834** | **0.774** | **0.895** |

**Why Gradient Boosting?** My rule: take the best ROC AUC, but prefer a simpler
model if it is within one standard error. No simpler model was close enough.
The differences are small, and Logistic Regression is a good choice too.

![Model comparison](results/figures/models.png)

## Steps

1. **Data.** The 891-passenger Kaggle training file, from a
   [public copy](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv).
   The code checks its SHA-256, so everyone works with the same file.
2. **Split.** 20% is put away before any exploring.
3. **Missing values.** Age: median of the same title (Mr, Mrs, Miss, Master),
   plus a flag. Cabin: only "written or not". Embarked: most common port.
4. **New features.** Title, family size, family type, log of fare.
5. **Encoding.** One-hot for categories, scaling for numbers.
6. **Models.** Two baselines and three models, tuned with random search.
7. **Test.** One time, at the end.

### How I avoided data leakage

- All preprocessing is inside one scikit-learn `Pipeline`, so medians and
  categories come only from the training rows of each fold.
- Tuned models are scored with **nested** cross-validation.
- A test checks that test passengers cannot change the filled ages.
- Relatives often share a ticket. When I keep each ticket in one fold, ROC AUC
  is lower (0.855), so the normal score is a little optimistic.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # tests
python -m titanic.train     # about 3 minutes, writes results/ and models/
python make_notebook.py     # rebuilds the notebook
python -m titanic.predict --sex female --pclass 1 --age 30 --fare 80
```

The seed is fixed. Running the training twice gave me the same `metrics.json`.
Other library versions can change the numbers a little; mine are saved in
[`results/metrics.json`](results/metrics.json).

## Key ideas

- **Why hide 179 passengers?** A model can remember the passengers it has seen.
  Only new passengers show how well it really predicts.
- **Why fill a missing "Master" age differently?** "Master" was the title for
  boys. The median age of "Mr" is an adult age, so it would turn children into
  adults, and small children had a better chance to survive.

## Files

```
titanic/data.py       load, check and split the data
titanic/features.py   features and preprocessing pipeline
titanic/train.py      compare, tune, choose, test
titanic/predict.py    predict for new passengers
titanic/plots.py      charts
notebooks/            the full story with charts and explanations
results/              scores, test predictions, figures
tests/                13 tests
```

## Limits

- Few passengers, all from one event.
- Feature importance shows what the model uses, not what caused survival.

## License

Code: MIT. This is a personal project, not a university submission.
