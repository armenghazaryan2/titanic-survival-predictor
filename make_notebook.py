"""Build and run notebooks/titanic.ipynb. Run after: python -m titanic.train"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Titanic: who survived?\n\nGoal: predict from the passenger list who survived, and explain why. "
       "Training takes about 3 minutes and lives in `titanic/train.py`. This notebook explores the data and reads the saved results."),
    code("import sys, json\nfrom pathlib import Path\nROOT = Path.cwd() if (Path.cwd() / 'titanic').exists() else Path.cwd().parent\n"
         "sys.path.insert(0, str(ROOT))\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom titanic import data, plots\nfrom titanic.features import make_features, TitleAgeImputer\n"
         "FIG = ROOT / 'results' / 'figures'\nFIG.mkdir(parents=True, exist_ok=True)\n"
         "def keep(fig, name):\n    fig.tight_layout(); fig.savefig(FIG / f'{name}.png'); plt.show()"),
    md("## 1. Data\n\nThe training file of the Kaggle Titanic competition: 891 passengers with known results."),
    code("df = data.load()\nprint(df.shape)\ndf.head()"),
    md("## 2. Split first\n\n20% of passengers are put away now. All charts below use only the training part, so the test part cannot influence my choices."),
    code("x_train, x_test, y_train, y_test = data.split(df)\ntrain = x_train.assign(Survived=y_train)\nprint(len(x_train), 'train,', len(x_test), 'test')\nprint(f'survived: {y_train.mean():.1%} train, {y_test.mean():.1%} test')"),
    md("## 3. Missing values"),
    code("missing = train.isna().sum()\npd.DataFrame({'missing': missing, 'share': (missing / len(train)).round(3)}).query('missing > 0')"),
    md("- **Cabin** is mostly empty. I keep only the fact that a cabin is written.\n- **Age** is missing for about 1 in 5. I fill it with the median age of the same title, and add a flag.\n- **Embarked** is almost complete. I use the most common port."),
    code("f = make_features(x_train)\nTitleAgeImputer().fit(f).by_title_"),
    md("'Master' was the title for boys. A single median for everybody would make these children adults."),
    md("## 4. Exploring"),
    code("keep(plots.survival_by_class_and_sex(train), 'class_and_sex')"),
    md("Sex and class matter most. Women in 1st and 2nd class almost all survived. In 3rd class about half of them did."),
    code("keep(plots.survival_by_age(train), 'age')"),
    md("Small children had a better chance. The oldest group is small, so its rate is not reliable."),
    code("f['Survived'] = y_train\nf.groupby('FamilyType')['Survived'].agg(['mean', 'count']).round(3)"),
    md("People in small families survived more often than people alone or in large families."),
    md("## 5. Models\n\nTwo baselines, then three models, each with default and tuned settings. Tuned scores use **nested** cross-validation: tuning is repeated inside every fold, so the score is not too optimistic. All preprocessing is inside the pipeline, so it is learned from training rows only."),
    code("table = pd.read_csv(ROOT / 'results/model_comparison.csv')\ntable.round(3)"),
    code("keep(plots.model_scores(table), 'models')"),
    code("m = json.loads((ROOT / 'results/metrics.json').read_text())\nprint('chosen:', m['chosen_model'])\nm['best_settings'][m['chosen_model']]"),
    md("**Why this model?** The rule was written before looking at the test set: take the best nested ROC AUC, but prefer a simpler model if it is within one standard error. Gradient Boosting was best and no simpler model was close enough. The differences between models are small."),
    md("## 6. Test set, used once"),
    code("t = m['test']\nprint(f\"accuracy {t['accuracy']:.1%} (95% interval {t['accuracy_95'][0]:.1%} to {t['accuracy_95'][1]:.1%})\")\n"
         "print(f\"rule 'women survive' {t['baseline_women_accuracy']:.1%}\")\nprint(f\"precision {t['precision']:.1%}, recall {t['recall']:.1%}, F1 {t['f1']:.3f}, ROC AUC {t['roc_auc']:.3f}\")\n"
         "keep(plots.confusion(t['confusion_matrix']), 'confusion')"),
    md("The model beats the simple rule by about 4 points. The test set has only 179 people, so the interval is wide and this lead is **not certain**. Test ROC AUC (0.837) is also lower than in cross-validation (0.895)."),
    code("g = m['grouped_by_ticket_cv']\nprint(f\"ROC AUC when relatives stay in the same fold: {g['roc_auc']:.3f}\")"),
    md("When people with the same ticket stay together, the score is lower. So part of the normal score comes from having relatives in both parts."),
    md("## 7. What the model uses"),
    code("keep(plots.importance(pd.read_csv(ROOT / 'results/permutation_importance.csv')), 'importance')"),
    md("The model reads the **title** from the name (Mr, Mrs, Miss, Master), which holds sex, age and marriage together. That is why Name is first. This shows what the model uses, not what caused survival."),
    md("## 8. Limits\n\n- Only 891 passengers, all from one event.\n- The score changes with the random split.\n- I did not submit to Kaggle, so I have no Kaggle score."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
path = Path(__file__).parent / "notebooks" / "titanic.ipynb"
path.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(path.parent)}}).execute()
nbf.write(nb, path)
print("saved", path)
