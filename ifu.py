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


def find_bias_points(X_test, y_test, preds, sensitive_feature):

    df_bias = pd.DataFrame({"group": sensitive_feature, "true": y_test, "pred": preds})

    # cas où le modèle refuse alors qu'il devrait accepter
    bias_cases = df_bias[
        (df_bias["group"] == 2) & (df_bias["true"] == 1) & (df_bias["pred"] == 0)
    ]

    print("Nombre de cas biaisés trouvés :", len(bias_cases))

    return bias_cases.index.tolist()


def fairness_metrics(y_true, y_pred, sensitive):
    df_fair = pd.DataFrame({"group": sensitive, "true": y_true, "pred": y_pred})
    groups = df_fair["group"].unique()

    # taux de prédiction positive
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

    return DPD, DI, EOD, pred_equality


if __name__ == "__main__":

    from machine_learning import X_train_scaled, y_train, X_test_scaled, y_test

    # Conversion en numpy
    X_train_scaled = np.array(X_train_scaled)
    y_train = np.array(y_train)
    X_test_scaled = np.array(X_test_scaled)
    y_test = np.array(y_test)

    # prédictions du modèle original
    original_model = joblib.load("logreg_best.pkl")
    y_pred_original = original_model.predict(X_test_scaled)

    from machine_learning import X_test

    sensitive_feature = X_test[" Personal_Status_Sex"]

    forget_indices = find_bias_points(
        X_test_scaled, y_test, y_pred_original, sensitive_feature
    )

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
    y_pred_ifu = updated_model.predict(X_test_scaled)
    # ------------------------------
    # FAIRNESS METRICS APRÈS IFU
    # ------------------------------

    # colonne sensible
    sensitive_feature = X_test[" Personal_Status_Sex"]

    # calcul des métriques de fairness existantes
    DPD, DI, EOD, PE = fairness_metrics(y_test, y_pred_ifu, sensitive_feature)

    # calcul du taux d'acceptation par groupe (Homme / Femme)
    # German Credit Dataset : Homme = [1, 3, 4], Femme = 2
    mask_male = sensitive_feature.isin([1, 3, 4])
    mask_female = sensitive_feature == 2

    acceptance_male = y_pred_ifu[mask_male].mean()
    acceptance_female = y_pred_ifu[mask_female].mean()

    print("\n===== FAIRNESS METRICS APRÈS IFU =====")
    print("Taux d'acceptation Homme :", round(acceptance_male, 4))
    print("Taux d'acceptation Femme :", round(acceptance_female, 4))
    print("Différence Homme-Femme :", round(acceptance_male - acceptance_female, 4))
    print("Demographic Parity Difference (DPD):", round(DPD, 4))
    print("Disparate Impact (DI):", round(DI, 4))
    print("Equal Opportunity Difference (EOD):", round(EOD, 4))
    print("Predictive Equality:", round(PE, 4))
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
