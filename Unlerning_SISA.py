# -*- coding: utf-8 -*-
"""
SISA Unlearning avec métriques complètes
- Utilise le dataset déjà traduit en anglais
- Oublie 50 clients (indices dataset original)
- Calcule : FA, MIA, RA, UD, UT, CC
"""

import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# =====================================================================
# 1. CHEMINS
# =====================================================================
DATA_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\German_Credit_English.csv"
SISA_MODEL_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\sisa_xgb_model.pkl"
SISA_MODEL_UNLEARNED_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\sisa_xgb_model_unlearned.pkl"

# =====================================================================
# 2. CHARGER DATASET (Déjà en anglais)
# =====================================================================
df = pd.read_csv(DATA_PATH)

TARGET_COL = "Credit_Risk_Target"

X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL].astype(int)

# =====================================================================
# 3. TRAIN/TEST SPLIT
# =====================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =====================================================================
# 4. CHARGER LE MODÈLE SISA EXISTANT
# =====================================================================
sisa_data = joblib.load(SISA_MODEL_PATH)
sisa_models = sisa_data["models"]
K = sisa_data["K"]

print(f"📥 Modèle SISA chargé ({K} shards).")

# =====================================================================
# 5. LISTES DE FEATURES (Anglais)
# =====================================================================
numerical_features = ['Duration_Months', 'Credit_Amount', 'Age_Years']
categorical_features = [c for c in X.columns if c not in numerical_features]

def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ])

best_params = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.2,
    "reg_lambda": 0.8,
}

# =====================================================================
# 6. RECONSTRUIRE LES SHARDS À PARTIR DE X_train
# =====================================================================
shards_indices = np.array_split(X_train.index.to_numpy(), K)

def sisa_predict(models_list, X_input):
    """Prédiction SISA : moyenne des probas de tous les shards."""
    preds = []
    for pipe in models_list:
        proba = pipe.predict_proba(X_input)[:, 1]
        preds.append(proba)
    return np.mean(preds, axis=0)

# =====================================================================
# 7. CHOISIR 50 CLIENTS À OUBLIER
# =====================================================================
rng = np.random.default_rng(123)
train_indices = X_train.index.to_numpy()
n_forget = min(len(train_indices), 50)

clients_a_oublier = rng.choice(train_indices, size=n_forget, replace=False)
clients_a_oublier = list(clients_a_oublier)

print(f"\n🧾 On va oublier {len(clients_a_oublier)} clients.")

# =====================================================================
# 8. ACCURACY AVANT UNLEARNING
# =====================================================================
proba_before_test = sisa_predict(sisa_models, X_test)
acc_before = accuracy_score(y_test, (proba_before_test > 0.5).astype(int))
print(f"\n🎯 Accuracy SISA avant unlearning : {acc_before:.3f}")

X_forget = X.loc[clients_a_oublier]
y_forget = y.loc[clients_a_oublier]
proba_before_forget = sisa_predict(sisa_models, X_forget)
acc_before_forget = accuracy_score(y_forget, (proba_before_forget > 0.5).astype(int))
print(f"🎯 Accuracy sur les oubliés (avant) : {acc_before_forget:.3f}")

# =====================================================================
# 9. FONCTION D'UNLEARNING SISA (RE-TRAIN SHARDS IMPACTÉS)
# =====================================================================
def sisa_unlearn(client_indices_to_forget):
    global sisa_models

    to_forget_in_train = [idx for idx in client_indices_to_forget if idx in X_train.index]
    if not to_forget_in_train:
        print("Aucun client à oublier dans le train.")
        return 0.0

    shard_to_drop = {sh_id: [] for sh_id in range(K)}
    for idx in to_forget_in_train:
        for shard_id, idxs in enumerate(shards_indices):
            if idx in idxs:
                shard_to_drop[shard_id].append(idx)
                break

    start_time = time.time()

    for shard_id, drop_list in shard_to_drop.items():
        if not drop_list:
            continue

        print(f"🔧 Réentraînement du shard {shard_id} (retrait de {len(drop_list)} clients)")

        idxs_shard = shards_indices[shard_id]
        idxs_new = [i for i in idxs_shard if i not in drop_list]

        X_shard_new = X_train.loc[idxs_new]
        y_shard_new = y_train.loc[idxs_new]

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            **best_params
        )

        pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", model)
        ])

        pipe.fit(X_shard_new, y_shard_new)
        sisa_models[shard_id] = pipe

    elapsed = time.time() - start_time
    return elapsed

# =====================================================================
# 10. LANCEMENT DE L'UNLEARNING
# =====================================================================
UT = sisa_unlearn(clients_a_oublier)

# =====================================================================
# 11. MESURES APRÈS
# =====================================================================
proba_after_test = sisa_predict(sisa_models, X_test)
acc_after = accuracy_score(y_test, (proba_after_test > 0.5).astype(int))

proba_after_forget = sisa_predict(sisa_models, X_forget)
acc_after_forget = accuracy_score(y_forget, (proba_after_forget > 0.5).astype(int))

# =====================================================================
# 12. CALCUL DES METRICS
# =====================================================================
print("\n======================")
print("📊 SISA UNLEARNING METRICS (ENGLISH DATA)")
print("======================\n")

FA_drop = acc_before_forget - acc_after_forget
MIA_score = float(np.mean(np.abs(proba_before_forget - proba_after_forget)))
RA = acc_after
UD = acc_after - acc_before

print(f"📉 Accuracy sur les oubliés AVANT : {acc_before_forget:.4f}")
print(f"📉 Accuracy sur les oubliés APRÈS : {acc_after_forget:.4f}")
print(f"📉 Forgetting Accuracy (drop) FA : {FA_drop:.4f}")
print(f"🕵️ MIA Score : {MIA_score:.4f}")
print(f"📈 Retained Accuracy (RA) : {RA:.4f}")
print(f"⚖️ Utility Drop (UD) : {UD:.4f}")
print(f"⏱️ Unlearning Time (UT) : {UT:.4f} sec")
print(f"💰 Computational Cost (CC) : {UT:.4f} sec")

# =====================================================================
# 13. SAUVEGARDE
# =====================================================================
joblib.dump({"models": sisa_models, "K": K}, SISA_MODEL_UNLEARNED_PATH)
print(f"\n💾 Modèle SISA unlearned sauvegardé.")