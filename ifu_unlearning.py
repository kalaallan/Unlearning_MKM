"""
import numpy as np
import joblib
from sklearn.metrics import accuracy_score  # Maintenant utilisé !


class IFU_Processor:
    def __init__(self, model_path):

        self.pipeline = joblib.load(model_path)
        self.svm = self.pipeline.named_steps["svm"]

    def compute_IFU_influence(self, X):

        return self.svm.decision_function(X)

    def apply_IFU_update(self, indices_to_forget):

        dual_coef = self.svm.dual_coef_.copy()
        support_indices = self.svm.support_

        count = 0
        for idx in indices_to_forget:
            if idx in support_indices:
                internal_pos = np.where(support_indices == idx)[0][0]
                dual_coef[:, internal_pos] = 0
                count += 1

        self.svm.dual_coef_ = dual_coef
        print(
            f"IFU : {count} vecteurs supports (points d'influence) ont été neutralisés."
        )
        return self.pipeline


def run_ifu_process(X_train, y_train, X_test, y_test, indices_to_forget):
"
    # 1. Charger le modèle original pour comparer
    ifu = IFU_Processor("svm_adasyn_credit_model.pkl")

    # --- AJOUT : Mesure avant IFU ---
    preds_before = ifu.pipeline.predict(X_test)
    acc_before = accuracy_score(y_test, preds_before)

    # 2. Appliquer IFU (La chirurgie sur les poids)
    updated_pipeline = ifu.apply_IFU_update(indices_to_forget)

    # --- AJOUT : Mesure après IFU ---
    preds_after = updated_pipeline.predict(X_test)
    acc_after = accuracy_score(y_test, preds_after)

    print(f"Précision avant IFU: {acc_before:.4f}")
    print(f"Précision après IFU: {acc_after:.4f}")

    # 3. Sauvegarder le modèle "allégé"
    joblib.dump(updated_pipeline, "svm_adasyn_ifu_model.pkl")
    print("Modèle IFU sauvegardé sous 'svm_adasyn_ifu_model.pkl'.")
"""

import numpy as np
import joblib
from scipy.special import expit
from sklearn.metrics import accuracy_score, classification_report


# =====================================================
# IFU pour Régression Logistique L2
# =====================================================


def compute_ifu_logistic_l2(model, X, k=1.96):
    """
    Calcule l'IFU réel pour LogisticRegression avec L2.

    Parameters
    ----------
    model : sklearn.linear_model.LogisticRegression
    X : array (n_samples, n_features)
    k : float (1.96 = IC 95%)

    Returns
    -------
    p : probabilités
    sigma_p : incertitude
    ifu_low : borne basse
    ifu_high : borne haute
    """

    beta = model.coef_.flatten()
    intercept = model.intercept_[0]
    C = model.C
    lambda_reg = 1 / C

    # Design matrix avec intercept
    X_design = np.hstack([np.ones((X.shape[0], 1)), X])
    beta_full = np.hstack([intercept, beta])

    # Logits
    z = X_design @ beta_full
    p = expit(z)

    # Matrice W
    W = np.diag(p * (1 - p))

    # Hessienne régularisée
    XtWX = X_design.T @ W @ X_design

    I = np.eye(XtWX.shape[0])
    I[0, 0] = 0  # pas de régularisation sur intercept

    H = XtWX + lambda_reg * I

    # Inversion stable
    cov_beta = np.linalg.pinv(H)

    # Variance sur z
    var_z = np.sum(X_design @ cov_beta * X_design, axis=1)

    # Delta method
    sigma_p = p * (1 - p) * np.sqrt(var_z)

    # Intervalle IFU
    ifu_low = p - k * sigma_p
    ifu_high = p + k * sigma_p

    return p, sigma_p, ifu_low, ifu_high


# =====================================================
# Fonction principale
# =====================================================


def run_ifu_analysis(model_path, X_test, y_test):
    """
    Charge le modèle sauvegardé et applique IFU
    """

    print("\n🔹 Chargement du modèle...")
    pipeline = joblib.load(model_path)

    # Extraire la régression logistique
    logreg = pipeline.named_steps["lr"]

    print("✔ Modèle chargé")

    # Accuracy normale
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n--- Performance Classique ---")
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # =========================
    # IFU
    # =========================

    print("\n🔹 Calcul IFU en cours...")

    p, sigma, ifu_low, ifu_high = compute_ifu_logistic_l2(logreg, X_test)

    ifu_width = ifu_high - ifu_low

    print("\n--- Résultats IFU ---")
    print(f"IFU moyen : {np.mean(ifu_width):.6f}")
    print(f"IFU min : {np.min(ifu_width):.6f}")
    print(f"IFU max : {np.max(ifu_width):.6f}")

    # IFU par classe prédite
    pred_class = (p >= 0.5).astype(int)

    ifu_class0 = np.mean(ifu_width[pred_class == 0])
    ifu_class1 = np.mean(ifu_width[pred_class == 1])

    print(f"IFU classe 0 : {ifu_class0:.6f}")
    print(f"IFU classe 1 : {ifu_class1:.6f}")

    return {
        "accuracy": acc,
        "ifu_mean": np.mean(ifu_width),
        "ifu_class0": ifu_class0,
        "ifu_class1": ifu_class1,
    }


# =====================================================
# Exécution directe
# =====================================================

if __name__ == "__main__":

    from machine_learning import X_test_scaled, y_test

    run_ifu_analysis(
        "logreg_adasyn_best.pkl",
        X_test_scaled,
        y_test
    )
    # IMPORTANT :
    # Tu dois charger ici les mêmes X_test_scaled et y_test
    # que dans ton fichier machine_learning.py

    print("⚠️  Charge ici X_test_scaled et y_test avant exécution.")
    print("Exemple :")
    print("from machine_learning import X_test_scaled, y_test")
    print("run_ifu_analysis('logreg_adasyn_best.pkl', X_test_scaled, y_test)")
