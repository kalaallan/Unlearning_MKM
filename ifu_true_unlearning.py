import numpy as np
import joblib
import time
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    recall_score,
    f1_score,
)


"""
class TrueIFU:

    def __init__(self, model_path, X_train, y_train):

        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline.named_steps["lr"]

        # FORCER EN NUMPY
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

        self.beta = self.model.coef_.flatten()
        self.intercept = self.model.intercept_[0]
        self.C = self.model.C
        self.lambda_reg = 1 / self.C

    def _compute_hessian(self):

        X_design = np.hstack([np.ones((self.X_train.shape[0], 1)), self.X_train])

        beta_full = np.hstack([self.intercept, self.beta])

        z = X_design @ beta_full
        p = expit(z)

        W = np.diag(p * (1 - p))
        XtWX = X_design.T @ W @ X_design

        I = np.eye(XtWX.shape[0])
        I[0, 0] = 0  # pas de régularisation sur intercept

        H = XtWX + self.lambda_reg * I

        return H, X_design, p

    def forget_points(self, indices):

        print(f"\n🔹 Oubli de {len(indices)} points")

        H, X_design, p = self._compute_hessian()
        H_inv = np.linalg.inv(H)

        beta_full = np.hstack([self.intercept, self.beta])
        delta_total = np.zeros_like(beta_full)

        for idx in indices:
            x_i = X_design[idx]
            y_i = self.y_train[idx]
            p_i = p[idx]

            grad_i = (p_i - y_i) * x_i
            delta_total += H_inv @ grad_i

        beta_new = beta_full - delta_total

        self.intercept = beta_new[0]
        self.beta = beta_new[1:]

        self.model.intercept_ = np.array([self.intercept])
        self.model.coef_ = self.beta.reshape(1, -1)

        print("✔ Points oubliés via IFU")

        return self.pipeline


def evaluate_model(model, X_test, y_test):

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("\n--- Performance après unlearning ---")
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, preds))


if __name__ == "__main__":

    from machine_learning import (
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
    )
    # 🔧 Conversion en numpy pour éviter erreurs pandas index
    X_train_scaled = np.array(X_train_scaled)
    y_train = np.array(y_train)
    X_test_scaled = np.array(X_test_scaled)
    y_test = np.array(y_test)
    forget_indices = list(range(10))

    # Séparer forget / retain
    X_forget = X_train_scaled[forget_indices]
    y_forget = y_train[forget_indices]

    retain_mask = np.ones(len(X_train_scaled), dtype=bool)
    retain_mask[forget_indices] = False

    X_retain = X_train_scaled[retain_mask]
    y_retain = y_train[retain_mask]

    # Charger modèle original pour baseline
    original_pipeline = joblib.load("logreg_adasyn_best.pkl")
    original_acc = accuracy_score(y_test, original_pipeline.predict(X_test_scaled))

    # ---- UNLEARNING TIME ----
    start_time = time.time()

    ifu = TrueIFU(
        "logreg_adasyn_best.pkl",
        X_train_scaled,
        y_train,
    )

    updated_model = ifu.forget_points(forget_indices)

    unlearning_time = time.time() - start_time

    # ---- TEST ACC ----
    new_acc = accuracy_score(y_test, updated_model.predict(X_test_scaled))

    # ---- FA ----
    FA = accuracy_score(y_forget, updated_model.predict(X_forget))

    # ---- RA ----
    RA = accuracy_score(y_retain, updated_model.predict(X_retain))

    # ---- UD ----
    UD = original_acc - new_acc

    # ---- MIA SCORE ----
    prob_forget = updated_model.predict_proba(X_forget).max(axis=1).mean()
    prob_test = updated_model.predict_proba(X_test_scaled).max(axis=1).mean()
    MIA_score = prob_forget - prob_test

    # ---- CC ----
    d = X_train_scaled.shape[1]
    computational_cost = f"O({d}^3)"

    print("\n========= UNLEARNING METRICS =========")
    print(f"Forgetting Accuracy (FA) : {FA:.4f}")
    print(f"Retained Accuracy (RA)   : {RA:.4f}")
    print(f"Utility Drop (UD)        : {UD:.4f}")
    print(f"Unlearning Time (UT)     : {unlearning_time:.4f} sec")
    print(f"Computational Cost (CC)  : {computational_cost}")
    print(f"MIA Score                : {MIA_score:.4f}")

    joblib.dump(updated_model, "logreg_ifu_true.pkl")
"""
"""
    def __init__(self, model_path, X_train, y_train):

        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline.named_steps["lr"]

        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

        self.beta = self.model.coef_.flatten()
        self.intercept = self.model.intercept_[0]
        self.C = self.model.C
        self.lambda_reg = 1 / self.C
"""


class TrueIFU:

    def __init__(self, model_path, X_train, y_train):
        # Charger modèle directement (pas de pipeline)
        self.model = joblib.load(model_path)

        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

        self.beta = self.model.coef_.flatten()
        self.intercept = self.model.intercept_[0]
        self.C = self.model.C
        self.lambda_reg = 1 / self.C

    def _compute_hessian(self):
        n, d = self.X_train.shape
        X_design = np.hstack([np.ones((n, 1)), self.X_train])
        beta_full = np.hstack([self.intercept, self.beta])

        z = X_design @ beta_full
        p = expit(z)

        # Vectorisation XtWX
        W = p * (1 - p)
        XtW = X_design.T * W
        XtWX = XtW @ X_design

        I = np.eye(d + 1)
        I[0, 0] = 0  # pas de régularisation sur l'intercept

        H = XtWX + self.lambda_reg * I
        return H, X_design, p

    def forget_points(self, indices):
        print(f"Oubli de {len(indices)} points")

        H, X_design, p = self._compute_hessian()
        beta_full = np.hstack([self.intercept, self.beta])

        # Vectorisation complète pour tous les points à oublier
        X_f = X_design[indices]
        y_f = self.y_train[indices]
        p_f = p[indices]

        grad_f = ((p_f - y_f)[:, None] * X_f).sum(axis=0)

        # Solve plutôt qu'inverse
        delta = np.linalg.solve(H, grad_f)
        beta_new = beta_full - delta

        self.intercept = beta_new[0]
        self.beta = beta_new[1:]

        self.model.intercept_ = np.array([self.intercept])
        self.model.coef_ = self.beta.reshape(1, -1)

        print("Points oubliés via IFU (Optimisé)")
        return self.model


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("\n--- Performance après unlearning ---")
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, preds))


"""
if __name__ == "__main__":

    from machine_learning import (
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
    )

    # 🔧 Conversion en numpy pour éviter erreurs pandas index
    X_train_scaled = np.array(X_train_scaled)
    y_train = np.array(y_train)
    X_test_scaled = np.array(X_test_scaled)
    y_test = np.array(y_test)
    forget_indices = list(range(30))

    # Séparer forget / retain
    X_forget = X_train_scaled[forget_indices]
    y_forget = y_train[forget_indices]

    retain_mask = np.ones(len(X_train_scaled), dtype=bool)
    retain_mask[forget_indices] = False

    X_retain = X_train_scaled[retain_mask]
    y_retain = y_train[retain_mask]

    # Charger modèle original pour baseline
    original_pipeline = joblib.load("logreg_adasyn_best.pkl")
    original_acc = accuracy_score(y_test, original_pipeline.predict(X_test_scaled))

    # ---- UNLEARNING TIME ----
    start_time = time.time()

    ifu = TrueIFU(
        "logreg_adasyn_best.pkl",
        X_train_scaled,
        y_train,
    )

    updated_model = ifu.forget_points(forget_indices)

    unlearning_time = time.time() - start_time

    # ---- TEST ACC ----
    new_acc = accuracy_score(y_test, updated_model.predict(X_test_scaled))

    # ---- FA ----
    FA = accuracy_score(y_forget, updated_model.predict(X_forget))

    # ---- RA ----
    RA = accuracy_score(y_retain, updated_model.predict(X_retain))

    # ---- UD ----
    UD = original_acc - new_acc
    
    # ---- MIA SCORE ----
    prob_forget = updated_model.predict_proba(X_forget).max(axis=1).mean()
    prob_test = updated_model.predict_proba(X_test_scaled).max(axis=1).mean()
    MIA_score = prob_forget - prob_test

    # ---- CC ----
    d = X_train_scaled.shape[1]
    computational_cost = f"O({d}^3)"

    print("\n========= UNLEARNING METRICS =========")
    print(f"Forgetting Accuracy (FA) : {FA:.4f}")
    print(f"Retained Accuracy (RA)   : {RA:.4f}")
    print(f"Utility Drop (UD)        : {UD:.4f}")
    print(f"Unlearning Time (UT)     : {unlearning_time:.4f} sec")
    print(f"Computational Cost (CC)  : {computational_cost}")
    print(f"MIA Score                : {MIA_score:.4f}")

    joblib.dump(updated_model, "logreg_ifu_true.pkl")


    # ================= TEST VALIDITE IFU =================

    # Charger modèle retrain (après suppression des mêmes points)
    retrain_model = joblib.load("logreg_adasyn_retrain_20points.pkl")

    ifu_lr = updated_model.named_steps["lr"]
    retrain_lr = retrain_model.named_steps["lr"]

    # Construire vecteurs paramètres
    beta_ifu = np.hstack([ifu_lr.intercept_, ifu_lr.coef_.flatten()])
    beta_retrain = np.hstack([retrain_lr.intercept_, retrain_lr.coef_.flatten()])

    # Distance L2
    coef_distance = np.linalg.norm(beta_ifu - beta_retrain)

    print("\n========= TEST IFU =========")
    print(f"Distance L2 des coefficients : {coef_distance:.6f}")

    if coef_distance < 1e-2:
        print("IFU très proche du retrain -> BON unlearning")
    elif coef_distance < 1e-1:
        print("IFU approximatif -> Acceptable")
    else:
        print("IFU loin du retrain -> MAUVAIS unlearning")
"""

# ------------------------------
# FAIRNESS METRICS (Groupe Sexe)
# ------------------------------


def fairness_metrics(y_true, y_pred, sensitive):
    df_fair = pd.DataFrame({"group": sensitive, "true": y_true, "pred": y_pred})

    # taux de prédiction positive par groupe
    acceptance = df_fair.groupby("group")["pred"].mean()

    # Demographic Parity Difference
    DPD = acceptance.max() - acceptance.min()

    # Disparate Impact
    DI = acceptance.min() / acceptance.max()

    # True Positive Rate
    TPR = df_fair.groupby("group").apply(
        lambda g: ((g["pred"] == 1) & (g["true"] == 1)).sum() / (g["true"] == 1).sum()
    )

    # Equal Opportunity Difference
    EOD = TPR.max() - TPR.min()

    # False Positive Rate
    FPR = df_fair.groupby("group").apply(
        lambda g: ((g["pred"] == 1) & (g["true"] == 0)).sum() / (g["true"] == 0).sum()
    )

    # Predictive Equality
    pred_equality = FPR.max() - FPR.min()

    return acceptance, DPD, DI, EOD, pred_equality


if __name__ == "__main__":

    from machine_learning import X_train_scaled, y_train, X_test_scaled, y_test

    # Conversion en numpy
    X_train_scaled = np.array(X_train_scaled)
    y_train = np.array(y_train)
    X_test_scaled = np.array(X_test_scaled)
    y_test = np.array(y_test)

    forget_indices = list(range(50))

    # Séparer forget / retain
    X_forget = X_train_scaled[forget_indices]
    y_forget = y_train[forget_indices]

    retain_mask = np.ones(len(X_train_scaled), dtype=bool)
    retain_mask[forget_indices] = False
    X_retain = X_train_scaled[retain_mask]
    y_retain = y_train[retain_mask]

    # Charger le modèle original sans ADASYN
    original_model = joblib.load("logreg_best.pkl")
    original_acc = accuracy_score(y_test, original_model.predict(X_test_scaled))

    # ---- UNLEARNING ----
    start_time = time.time()
    ifu = TrueIFU("logreg_best.pkl", X_train_scaled, y_train)
    updated_model = ifu.forget_points(forget_indices)

    # prédictions du modèle IFU
    y_pred_ifu = updated_model.predict(X_test_scaled)

    # colonne sensible : sexe (German Credit Dataset)
    from machine_learning import X_test

    sensitive_feature = X_test[" Personal_Status_Sex"]  # 1 = male, 2 = female, etc.

    acceptance, DPD, DI, EOD, PE = fairness_metrics(
        y_test, y_pred_ifu, sensitive_feature
    )

    print("\n===== FAIRNESS METRICS APRÈS IFU =====")
    print("Taux d'acceptation par groupe :", acceptance.to_dict())
    print("Demographic Parity Difference (DPD):", round(DPD, 4))
    print("Disparate Impact (DI):", round(DI, 4))
    print("Equal Opportunity Difference (EOD):", round(EOD, 4))
    print("Predictive Equality:", round(PE, 4))

    # Différence d’acceptation hommes vs femmes
    if 1 in acceptance.index and 2 in acceptance.index:
        diff_gender = acceptance.loc[1] - acceptance.loc[2]
        print("Différence taux acceptation Homme-Femme:", round(diff_gender, 4))
    unlearning_time = time.time() - start_time

    # ---- TEST ACC ----
    new_acc = accuracy_score(y_test, updated_model.predict(X_test_scaled))

    # prédictions IFU
    y_pred_ifu = updated_model.predict(X_test_scaled)

    # métriques classification
    recall_weighted = recall_score(y_test, y_pred_ifu, average="weighted")
    f1_weighted = f1_score(y_test, y_pred_ifu, average="weighted")

    print("\n========= PERFORMANCE DU MODÈLE IFU =========")
    print(f"Accuracy                : {new_acc:.4f}")
    print(f"Recall (weighted)       : {recall_weighted:.4f}")
    print(f"F1-score (weighted)     : {f1_weighted:.4f}")

    # ---- FA / RA / UD / MIA ----
    FA = accuracy_score(y_forget, updated_model.predict(X_forget))
    RA = accuracy_score(y_retain, updated_model.predict(X_retain))
    UD = original_acc - new_acc
    prob_forget = updated_model.predict_proba(X_forget).max(axis=1).mean()
    prob_test = updated_model.predict_proba(X_test_scaled).max(axis=1).mean()
    MIA_score = prob_forget - prob_test
    d = X_train_scaled.shape[1]
    computational_cost = f"O({d}^3)"

    print("\n========= UNLEARNING METRICS SANS ADASYN =========")
    print(f"Forgetting Accuracy (FA) : {FA:.4f}")
    print(f"Retained Accuracy (RA)   : {RA:.4f}")
    print(f"Utility Drop (UD)        : {UD:.4f}")
    print(f"Unlearning Time (UT)     : {unlearning_time:.4f} sec")
    print(f"Computational Cost (CC)  : {computational_cost}")
    print(f"MIA Score                : {MIA_score:.4f}")

    joblib.dump(updated_model, "logreg_ifu_no_adasyn.pkl")
"""
    # ================= TEST VALIDITE IFU =================
    retrain_model = joblib.load("logreg_retrain_20points_no_adasyn.pkl")

    ifu_lr = updated_model
    retrain_lr = retrain_model

    beta_ifu = np.hstack([ifu_lr.intercept_, ifu_lr.coef_.flatten()])
    beta_retrain = np.hstack([retrain_lr.intercept_, retrain_lr.coef_.flatten()])

    coef_distance = np.linalg.norm(beta_ifu - beta_retrain)

    print("\n========= TEST IFU SANS ADASYN =========")
    print(f"Distance L2 des coefficients : {coef_distance:.6f}")

    if coef_distance < 1e-2:
        print("IFU très proche du retrain -> BON unlearning")
    elif coef_distance < 1e-1:
        print("IFU approximatif -> Acceptable")
    else:
        print("IFU loin du retrain -> MAUVAIS unlearning")
"""
