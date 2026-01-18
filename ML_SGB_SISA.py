# -*- coding: utf-8 -*-
"""
SISA Unlearning + XGBoost
Version corrigée : Utilise les colonnes déjà traduites en anglais.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# ============================================================
# 1. CHARGEMENT DU CSV (Déjà en anglais)
# ============================================================
# Assurez-vous que le fichier pointé est bien la version avec les titres anglais
FILE_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\German_Credit_English.csv"
df = pd.read_csv(FILE_PATH)

# On définit la cible (Y) basée sur le nouveau nom de colonne
TARGET_COL = "Credit_Risk_Target"

X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL].astype(int)

# ============================================================
# 2. TRAIN/TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ============================================================
# 3. LISTES DE FEATURES (Adaptées aux noms anglais)
# ============================================================
# On identifie les colonnes numériques selon les nouveaux titres
numerical_features = ['Duration_Months', 'Credit_Amount', 'Age_Years']
categorical_features = [c for c in X.columns if c not in numerical_features]

def make_preprocessor():
    """Crée un nouveau préprocesseur indépendant."""
    return ColumnTransformer([
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ])

# ============================================================
# 4. HYPERPARAMS
# ============================================================
best_params = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.2,
    "reg_lambda": 0.8,
}

# ============================================================
# 5. CONSTRUCTION SISA (10 SHARDS)
# ============================================================
K = 10
print(f"\n📦 Construction du modèle SISA avec {K} shards...")

shards_X = np.array_split(X_train, K)
shards_y = np.array_split(y_train, K)

sisa_models = []  # liste des pipelines (un par shard)

for shard_id in range(K):
    print(f"🔧 Entraînement shard {shard_id+1}/{K}...")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        **best_params
    )

    preprocessor = make_preprocessor()

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipe.fit(shards_X[shard_id], shards_y[shard_id])
    sisa_models.append(pipe)

# ============================================================
# 6. SAUVEGARDE SISA
# ============================================================
SAVE_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\sisa_xgb_model.pkl"
joblib.dump({"models": sisa_models, "K": K}, SAVE_PATH)

print(f"\n💾 Modèle SISA XGB sauvegardé sous : {SAVE_PATH}")

# ============================================================
# 7. FONCTION DE PRÉDICTION ET ÉVALUATION
# ============================================================
def sisa_predict(X_input):
    preds = []
    for pipe in sisa_models:
        proba = pipe.predict_proba(X_input)[:, 1]
        preds.append(proba)
    return np.mean(preds, axis=0)

# Calcul des prédictions
test_pred_proba = sisa_predict(X_test)
sisa_pred_binary = (test_pred_proba > 0.5).astype(int)

# Calcul de l'accuracy
acc_sisa = accuracy_score(y_test, sisa_pred_binary)

print("\n🔍 Exemple prédictions SISA (probabilités) :", test_pred_proba[:5])
print("🎯 Accuracy du modèle SISA (avant unlearning) :", acc_sisa)