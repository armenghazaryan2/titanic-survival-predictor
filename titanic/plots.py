"""Charts for the notebook and README."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def survival_by_class_and_sex(df):
    rate = df.groupby(["Pclass", "Sex"])["Survived"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for shift, sex, color in ((-.2, "female", BLUE), (.2, "male", ORANGE)):
        bars = ax.bar(np.arange(3) + shift, rate[sex], .38, color=color, label=sex)
        ax.bar_label(bars, [f"{v:.0%}" for v in rate[sex]], padding=3, color=INK)
    ax.set_xticks(range(3), ["1st class", "2nd class", "3rd class"])
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(axis="x", visible=False)
    ax.set_title("Survival rate by class and sex")
    ax.legend(frameon=False, ncols=2, loc="upper right")
    return fig


def survival_by_age(df):
    edges = [0, 5, 10, 15, 20, 30, 40, 50, 60, 81]
    names = [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])]
    known = df.dropna(subset=["Age"])
    place = np.digitize(known["Age"], edges) - 1
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rate = [known["Survived"][place == i].mean() for i in range(len(names))]
    count = [(place == i).sum() for i in range(len(names))]
    bars = ax.bar(names, rate, .7, color=BLUE)
    ax.bar_label(bars, [f"n={c}" for c in count], padding=3, color=MUTED, fontsize=9)
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Age")
    ax.set_title("Survival rate by age (passengers with a known age)")
    return fig


def model_scores(table):
    t = table.iloc[::-1]
    names = [m if s == "baseline" else f"{m} ({s})" for m, s in zip(t["model"], t["stage"])]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.errorbar(t["roc_auc"], names, xerr=t["roc_auc_sd"], fmt="o", ms=8, color=BLUE, lw=2)
    for y, v in enumerate(t["roc_auc"]):
        ax.annotate(f"{v:.3f}", (v, y), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xlim(.45, 1)
    ax.set_ylim(-.6, len(names) - .2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC AUC in cross-validation (line = 1 standard deviation between folds)")
    ax.set_title("Model comparison")
    return fig


def confusion(matrix):
    m = np.array(matrix)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(m, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#1757ac"]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=16,
                    color="white" if m[i, j] > m.max() / 2 else INK)
    ax.set_xticks([0, 1], ["died", "survived"])
    ax.set_yticks([0, 1], ["died", "survived"])
    ax.grid(False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
    ax.set_title("Test set results")
    return fig


def importance(table):
    t = table[~table["column"].isin(["PassengerId", "Ticket"])].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(t["column"], t["auc_drop"], .65, xerr=t["sd"], color=BLUE, ecolor=MUTED)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("How much ROC AUC falls when this column is shuffled")
    ax.set_title("What the model uses (test set)")
    return fig
