# retrain_logreg.py
import numpy as np
import joblib
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline

# --- CHARGEMENT DES DONNÉES ---
from machine_learning import X_train_scaled, y_train, X_test_scaled, y_test

# 🔧 Conversion en numpy (sécurité)
X_train_scaled = np.array(X_train_scaled)
y_train = np.array(y_train)
X_test_scaled = np.array(X_test_scaled)
y_test = np.array(y_test)

# --- INDICES À SUPPRIMER ---
indices_to_remove = np.arange(100)
print(f"🔹 Suppression de {len(indices_to_remove)} points du train")

# Séparer forget / retain AVANT suppression
X_forget = X_train_scaled[indices_to_remove]
y_forget = y_train[indices_to_remove]

retain_mask = np.ones(len(X_train_scaled), dtype=bool)
retain_mask[indices_to_remove] = False
X_retain = X_train_scaled[retain_mask]
y_retain = y_train[retain_mask]

# Suppression réelle
X_train_new = X_retain
y_train_new = y_retain

# --- PIPELINE ADASYN + LOGISTIC REGRESSION ---
pipe_lr_adasyn = Pipeline(
    [
        ("adasyn", ADASYN(random_state=42)),
        (
            "lr",
            LogisticRegression(
                max_iter=1000, solver="liblinear", penalty="l2", C=10, random_state=42
            ),
        ),
    ]
)

# Charger modèle original pour baseline
original_pipeline = joblib.load("logreg_adasyn_best.pkl")
original_acc = accuracy_score(y_test, original_pipeline.predict(X_test_scaled))

# --- ENTRAINEMENT + TIME ---
start_time = time.time()
pipe_lr_adasyn.fit(X_train_new, y_train_new)
retrain_time = time.time() - start_time

print("✔ Nouveau modèle entraîné après suppression")

# --- ÉVALUATION TEST ---
y_pred = pipe_lr_adasyn.predict(X_test_scaled)
new_acc = accuracy_score(y_test, y_pred)

print("\n--- Performance après retrain ---")
print(f"Accuracy : {new_acc:.4f}")
print(classification_report(y_test, y_pred))
print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))

# ================= METRICS =================

# Forgetting Accuracy
FA = accuracy_score(y_forget, pipe_lr_adasyn.predict(X_forget))

# Retained Accuracy
RA = accuracy_score(y_retain, pipe_lr_adasyn.predict(X_retain))

# Utility Drop
UD = original_acc - new_acc

# MIA Score (baseline simple)
prob_forget = pipe_lr_adasyn.predict_proba(X_forget).max(axis=1).mean()
prob_test = pipe_lr_adasyn.predict_proba(X_test_scaled).max(axis=1).mean()
MIA_score = prob_forget - prob_test

# Computational Cost (approximation retrain)
n, d = X_train_new.shape
computational_cost = f"O(n·d^2) ≈ O({n}·{d}^2)"

print("\n========= RETRAIN METRICS =========")
print(f"Forgetting Accuracy (FA) : {FA:.4f}")
print(f"Retained Accuracy (RA)   : {RA:.4f}")
print(f"Utility Drop (UD)        : {UD:.4f}")
print(f"Retrain Time (UT)        : {retrain_time:.4f} sec")
print(f"Computational Cost (CC)  : {computational_cost}")
print(f"MIA Score                : {MIA_score:.4f}")

# --- SAUVEGARDE ---
joblib.dump(pipe_lr_adasyn, "logreg_adasyn_retrain_20points.pkl")
print("\nModèle retrain sauvegardé sous 'logreg_adasyn_retrain_20points.pkl'")
