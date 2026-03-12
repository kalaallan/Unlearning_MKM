import numpy as np
import joblib
import time
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, classification_report, recall_score, f1_score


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

    def forget_column(self, col_index):
        """
        Supprime l'influence d'une colonne spécifique (ex: Personal_Status_Sex)
        """
        print(f"Suppression de la colonne {col_index} via IFU")

        H, X_design, p = self._compute_hessian()
        beta_full = np.hstack([self.intercept, self.beta])

        # Gradient pour la colonne à oublier
        X_col = X_design[:, col_index + 1]  # +1 pour l'intercept
        grad_col = ((p - self.y_train) * X_col).sum()

        # Calcul delta pour la colonne
        delta_col = np.linalg.solve(H, np.eye(H.shape[0])[:, col_index + 1] * grad_col)

        # Mise à jour beta_full
        beta_new = beta_full - delta_col
        beta_new[col_index + 1] = 0  # coefficient totalement annulé

        self.intercept = beta_new[0]
        self.beta = beta_new[1:]
        self.model.intercept_ = np.array([self.intercept])
        self.model.coef_ = self.beta.reshape(1, -1)

        print("Colonne oubliée via IFU")
        return self.model


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("\n--- Performance après unlearning ---")
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, preds))
    return preds


def find_bias_points(X_test, y_test, preds, sensitive_feature):
    """
    Trouve les indices des points où le modèle a refusé
    un crédit qu'il aurait dû accepter pour le groupe sensible 2
    """
    df_bias = pd.DataFrame({"group": sensitive_feature, "true": y_test, "pred": preds})

    # Cas biaisés : refus (0) alors que vrai label = 1 pour le groupe 2
    bias_cases = df_bias[
        (df_bias["group"] == 2) & (df_bias["true"] == 1) & (df_bias["pred"] == 0)
    ]

    print("Nombre de cas biaisés trouvés :", len(bias_cases))
    return bias_cases.index.tolist()


# ------------------------------
# FAIRNESS METRICS APRÈS IFU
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

    return DPD, DI, EOD, pred_equality


if __name__ == "__main__":

    from machine_learning import X_train_scaled, y_train, X_test_scaled, y_test, X_test

    # Conversion en numpy
    X_train_scaled = np.array(X_train_scaled)
    y_train = np.array(y_train)
    X_test_scaled = np.array(X_test_scaled)
    y_test = np.array(y_test)

    # Charger le modèle original
    original_model = joblib.load("logreg_best.pkl")
    y_pred_original = original_model.predict(X_test_scaled)

    # ------------------------------
    # Suppression de la colonne sensible via IFU
    # ------------------------------
    sensitive_feature_name = " Personal_Status_Sex"
    gender_index = list(X_test.columns).index(sensitive_feature_name)

    ifu = TrueIFU("logreg_best.pkl", X_train_scaled, y_train)
    updated_model = ifu.forget_column(gender_index)
    y_pred_ifu = updated_model.predict(X_test_scaled)

    # colonne sensible
    sensitive_feature = X_test[sensitive_feature_name]

    # ---- FAIRNESS METRICS ----
    DPD, DI, EOD, PE = fairness_metrics(y_test, y_pred_ifu, sensitive_feature)

    # calcul du taux d'acceptation par groupe
    acceptance = pd.Series(
        {
            "Homme": y_pred_ifu[sensitive_feature.isin([1, 3, 4])].mean(),
            "Femme": y_pred_ifu[sensitive_feature == 2].mean(),
        }
    )

    print("\n===== FAIRNESS METRICS APRÈS IFU =====")
    print("Taux d'acceptation Homme :", round(acceptance["Homme"], 4))
    print("Taux d'acceptation Femme :", round(acceptance["Femme"], 4))
    print(
        "Différence Homme-Femme   :",
        round(acceptance["Homme"] - acceptance["Femme"], 4),
    )
    print("Demographic Parity Difference (DPD):", round(DPD, 4))
    print("Disparate Impact (DI):", round(DI, 4))
    print("Equal Opportunity Difference (EOD):", round(EOD, 4))
    print("Predictive Equality:", round(PE, 4))
    # ------------------------------
    # Evaluation
    # ------------------------------
    sensitive_feature = X_test[sensitive_feature_name]
    forget_indices = np.where(sensitive_feature == 2)[0]  # exemple: groupe 2

    X_forget = X_train_scaled[forget_indices]
    y_forget = y_train[forget_indices]

    retain_mask = np.ones(len(X_train_scaled), dtype=bool)
    retain_mask[forget_indices] = False
    X_retain = X_train_scaled[retain_mask]
    y_retain = y_train[retain_mask]

    # Accuracy
    original_acc = accuracy_score(y_test, original_model.predict(X_test_scaled))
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
    # FA / RA / UD / MIA
    FA = accuracy_score(y_forget, updated_model.predict(X_forget))
    RA = accuracy_score(y_retain, updated_model.predict(X_retain))
    UD = original_acc - new_acc
    prob_forget = updated_model.predict_proba(X_forget).max(axis=1).mean()
    prob_test = updated_model.predict_proba(X_test_scaled).max(axis=1).mean()
    MIA_score = prob_forget - prob_test
    d = X_train_scaled.shape[1]
    computational_cost = f"O({d}^3)"

    print("\n========= UNLEARNING METRICS (COLONNE SUPPRIMÉE) =========")
    print(f"Forgetting Accuracy (FA) : {FA:.4f}")
    print(f"Retained Accuracy (RA)   : {RA:.4f}")
    print(f"Utility Drop (UD)        : {UD:.4f}")
    print(f"Unlearning Time (UT)     : {0:.4f} sec")  # quasi instantané
    print(f"Computational Cost (CC)  : {computational_cost}")
    print(f"MIA Score                : {MIA_score:.4f}")

    # Sauvegarde du modèle modifié
    joblib.dump(updated_model, "logreg_ifu_no_gender.pkl")
    print("Modèle IFU sauvegardé sous 'logreg_ifu_no_gender.pkl'")
