import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sisa import train_sisa, sisa_unlearn, eval_sisa


# -----------------------------
# Chargement du dataset
# -----------------------------
df = pd.read_csv("german_data_credit.csv")
df.columns = df.columns.str.strip()  # supprime les espaces dans les noms de colonnes

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split train / test FIXE (important pour comparer)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   
)

print(f"Train size : {len(X_train)}")
print(f"Test size  : {len(X_test)}")



# -----------------------------
# Fonction entraînement + évaluation
# -----------------------------
def train_eval_logreg(Xtr, ytr, Xte, yte, title=""):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    model = LogisticRegression(
        C=1,
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    model.fit(Xtr_s, ytr)
    y_pred = model.predict(Xte_s)

    print(f"\n--- {title} ---")
    print(classification_report(yte, y_pred))

    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(yte, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Prédictions")
    plt.ylabel("Vrais labels")
    plt.show()

# -----------------------------
# Baseline (train complet)
# -----------------------------
train_eval_logreg(
    X_train,
    y_train,
    X_test,
    y_test,
    "Baseline (train complet)"
)

# -----------------------------
# Suppression ALÉATOIRE de 10 lignes
# -----------------------------
np.random.seed(42)  # reproductible

indices_train = np.arange(len(X_train))
indices_remove = np.random.choice(indices_train, size=100, replace=False)

X_train_minusX = X_train.drop(X_train.index[indices_remove])
y_train_minusX = y_train.drop(y_train.index[indices_remove])

print("\n--- Unlearning ---")
print(f"Lignes supprimées : {len(indices_remove)}")
print(f"Taille train après suppression : {len(X_train_minusX)}")

# -----------------------------
# Retrain après unlearning
# -----------------------------
train_eval_logreg(
    X_train_minusX,
    y_train_minusX,
    X_test,
    y_test,
    "Retrain après suppression aléatoire de 10 lignes"
)


# -----------------------------
# SISA après unlearning
# -----------------------------
removed_real_index = X_train.index[indices_remove] 

n_shards = 5
n_slices = 5
seed = 42

shards_full, _ = train_sisa(
    X_train, y_train,
    n_shards=n_shards,
    n_slices=n_slices,
    seed=seed
)
eval_sisa(shards_full, X_test, y_test, title="SISA (train complet)")

# -----------------------------
# 2) Unlearning SISA (retrain partiel)
# -----------------------------
shards_unlearned = sisa_unlearn(
    shards_full=shards_full,
    X_train_full=X_train,
    y_train_full=y_train,
    removed_real_index=removed_real_index,
    n_slices=n_slices,
    seed=seed
)
eval_sisa(shards_unlearned, X_test, y_test, title="SISA après unlearning")