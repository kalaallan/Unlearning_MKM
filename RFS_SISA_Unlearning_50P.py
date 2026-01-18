# -*- coding: utf-8 -*-
"""
Retrain-from-scratch baseline avec SISA
- On recharge le modèle SISA original (en anglais)
- On calcule les métriques AVANT
- On supprime 50 clients du train et on RECONSTRUIT SISA de zéro
- On recalcule les métriques APRÈS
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
# Assurez-vous d'utiliser le fichier CSV avec les titres anglais
DATA_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\German_Credit_English.csv"
SISA_MODEL_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\sisa_xgb_model.pkl"
SISA_MODEL_RFS_PATH = r"C:\Users\mateo\OneDrive\Documents\Master_Projet\sisa_xgb_model_rfs_50.pkl"

# =====================================================================
# 2. CHARGER DATASET (Déjà en anglais)
# =====================================================================
df = pd.read_csv(DATA_PATH)

TARGET_COL = "Credit_Risk_Target"

X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL].astype(int)

# =====================================================================
# 3. TRAIN/TEST SPLIT IDENTIQUE
# =====================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =====================================================================
# 4. CHARGER LE MODÈLE SISA ORIGINAL
# =====================================================================
sisa_data = joblib.load(SISA_MODEL_PATH)
sisa_models_orig = sisa_data["models"]
K = sisa_data["K"]

print(f"📥 Modèle SISA original chargé ({K} shards).")

# =====================================================================
# 5. FEATURES ANGLAISES + PREPROCESSOR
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

def sisa_predict(models_list, X_input):
    preds = []
    for pipe in models_list:
        proba = pipe.predict_proba(X_input)[:, 1]
        preds.append(proba)
    return np.mean(preds, axis=0)

# =====================================================================
# 6. DÉFINIR LES 50 CLIENTS À OUBLIER
# =====================================================================
clients_a_oublier = list(df.sample(50, random_state=42).index)

# Vérifier qu'ils sont bien dans le train
clients_in_train = [idx for idx in clients_a_oublier if idx in X_train.index]
print(f"✅ Nombre de clients à retirer du train : {len(clients_in_train)}")

# Données des oubliés (pour calcul de métriques)
X_forget = X.loc[clients_in_train]
y_forget = y.loc[clients_in_train]

# =====================================================================
# 7. METRICS AVANT UNLEARNING
# =====================================================================
proba_before_test = sisa_predict(sisa_models_orig, X_test)
y_pred_before = (proba_before_test > 0.5).astype(int)
acc_before = accuracy_score(y_test, y_pred_before)
print(f"\n🎯 Accuracy SISA AVANT unlearning : {acc_before:.3f}")

proba_before_forget = sisa_predict(sisa_models_orig, X_forget)
y_pred_before_forget = (proba_before_forget > 0.5).astype(int)
acc_before_forget = accuracy_score(y_forget, y_pred_before_forget)
print(f"🎯 Accuracy sur les clients oubliés AVANT : {acc_before_forget:.3f}")

# =====================================================================
# 8. RETRAIN-FROM-SCRATCH : RECONSTRUIRE SISA SANS LES OUBLIÉS
# =====================================================================
print(f"\n🧨 Retrain-from-scratch SISA sans les {len(clients_in_train)} clients...")

X_train_rfs = X_train.drop(index=clients_in_train)
y_train_rfs = y_train.drop(index=clients_in_train)

# Nouveau split en shards sur les données restantes
shards_indices_rfs = np.array_split(X_train_rfs.index.to_numpy(), K)

sisa_models_rfs = []
start_time = time.time()

for shard_id in range(K):
    print(f"🔧 Entraînement shard {shard_id+1}/{K} (retrain-from-scratch)...")

    idxs_shard = shards_indices_rfs[shard_id]
    X_shard = X_train_rfs.loc[idxs_shard]
    y_shard = y_train_rfs.loc[idxs_shard]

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

    pipe.fit(X_shard, y_shard)
    sisa_models_rfs.append(pipe)

end_time = time.time()
UT = end_time - start_time
print(f"\n✔ Retrain-from-scratch SISA terminé en {UT:.4f} sec.")

# =====================================================================
# 9. METRICS APRÈS UNLEARNING
# =====================================================================
proba_after_test = sisa_predict(sisa_models_rfs, X_test)
y_pred_after = (proba_after_test > 0.5).astype(int)
acc_after = accuracy_score(y_test, y_pred_after)

proba_after_forget = sisa_predict(sisa_models_rfs, X_forget)
y_pred_after_forget = (proba_after_forget > 0.5).astype(int)
acc_after_forget = accuracy_score(y_forget, y_pred_after_forget)

# =====================================================================
# 10. BILAN DES MÉTRIQUES
# =====================================================================
print("\n======================")
print(f"📊 RETRAIN-FROM-SCRATCH RESULTS ({len(clients_in_train)} clients)")
print("======================\n")

FA_drop = acc_before_forget - acc_after_forget
MIA_score = float(np.mean(np.abs(proba_before_forget - proba_after_forget)))
RA = acc_after
UD = acc_after - acc_before

print(f"📉 Accuracy sur les oubliés APRÈS : {acc_after_forget:.4f}")
print(f"📉 Forgetting Accuracy (drop) FA : {FA_drop:.4f}")
print(f"🕵️ MIA Score (sur oubliés) : {MIA_score:.4f}")
print(f"📈 Retained Accuracy (RA) : {RA:.4f}")
print(f"⚖️ Utility Drop (UD) : {UD:.4f}")
print(f"⏱️ Unlearning Time (UT) : {UT:.4f} sec")

# =====================================================================
# 11. SAUVEGARDE
# =====================================================================
joblib.dump({"models": sisa_models_rfs, "K": K}, SISA_MODEL_RFS_PATH)
print(f"\n💾 Modèle SISA RFS sauvegardé sous : {SISA_MODEL_RFS_PATH}")