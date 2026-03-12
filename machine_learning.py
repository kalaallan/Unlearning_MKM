import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.pipeline import Pipeline

# Chargement du dataset plus exploration des données
try:
    df = pd.read_csv("german_data_credit.csv")
    print("Dataset chargé avec succès.")
except FileNotFoundError:
    print("Erreur : Le fichier 'german_data_credit.csv' est introuvable.")
    # Création d'un dataframe vide pour éviter les erreurs plus bas si le fichier manque
    df = pd.DataFrame()

"""
if not df.empty:
    # 2. Aperçu rapide
    print("\n--- Aperçu des 5 premières lignes ---")
    print(df.head())

    # 3. Vérification des dimensions
    print(f"\nDimensions du dataset : {df.shape[0]} lignes et {df.shape[1]} colonnes")

    # 4. Détection des valeurs manquantes (NaN)
    print("\n--- Vérification des valeurs manquantes ---")
    nan_count = df.isnull().sum()
    if nan_count.sum() > 0:
        print(nan_count[nan_count > 0]) # Affiche uniquement les colonnes avec des NaN
    else:
        print("Aucune valeur manquante détectée.")

    # 5. Détection des doublons
    print("\n--- Vérification des doublons ---")
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"Nombre de lignes en double : {duplicates}")
    else:
        print("Aucun doublon détecté.")

    # 6. Types de données et infos générales
    print("\n--- Types des colonnes ---")
    print(df.dtypes.value_counts())
   
    # 7. Résumé statistique (Optionnel mais recommandé)
    print("\n--- Résumé statistique des variables numériques ---")
    print(df.describe().T)"""

# Séparation des données et standardisation


if not df.empty:
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardisation
    # On calcule la moyenne/écart-type sur le TRAIN et on l'applique au TEST
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Données encodées et standardisées.")
    print(f"Exemple de ligne standardisée : \n{X_train_scaled[0]}")


"""
# =========================
# Application de SMOTE
# =========================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
X_train_smote_ns, y_train_smote_ns = smote.fit_resample(X_train, y_train)

print("SMOTE appliqué sur le jeu d'entraînement.")
print("Distribution AVANT SMOTE :")
print(y_train.value_counts())

print("\nDistribution APRÈS SMOTE :")
print(pd.Series(y_train_smote).value_counts())


# =========================
# ADASYN (sur-échantillonnage) sur le TRAIN uniquement
# =========================

adasyn = ADASYN(random_state=42)

X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_scaled, y_train)
X_train_adasyn_ns, y_train_adasyn_ns = adasyn.fit_resample(X_train, y_train)

print("ADASYN appliqué sur le jeu d'entraînement.")
print("Distribution AVANT ADASYN :")
print(y_train.value_counts())

print("\nDistribution APRÈS ADASYN :")
print(pd.Series(y_train_adasyn).value_counts())
"""

"""
if not df.empty:
    # 1. Calcul de la matrice de corrélation
    # Note : corr() ne calcule par défaut que les variables numériques
    corr_matrix = df.corr()

    # 2. Configuration de l'affichage
    plt.figure(figsize=(12, 10))
    
    # 3. Création de la heatmap
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    
    plt.title("Matrice de corrélation des variables du crédit")
    plt.show()

    # 4. Optionnel : Voir spécifiquement la corrélation avec la cible (y)
    print("\n--- Corrélation des variables avec la cible ---")
    # On suppose que la dernière colonne est votre cible
    target_corr = corr_matrix.iloc[:, -1].sort_values(ascending=False)
    print(target_corr)
    
"""
# Vérification de l'équilibre de la variable cible
"""
print("\n--- Analyse de la variable cible (y) ---")
counts = y.value_counts()
percentages = y.value_counts(normalize=True) * 100

# Affichage des chiffres
for label, count in counts.items():
    print(f"Classe {label} : {count} individus ({percentages[label]:.2f}%)")

# Visualisation graphique
plt.figure(figsize=(8, 5))
sns.countplot(x=y)
plt.title('Distribution des classes (Cible)')
plt.xlabel('Classe (Crédit)')
plt.ylabel('Nombre d\'individus')
plt.show()
"""
# nous avons un ratio de 70% de bons crédits (1) et 30% de mauvais crédits (0).
"""
# KNN

knn = KNeighborsClassifier()

# 2. Définition de la grille des paramètres à tester
# n_neighbors : on teste de 1 à 30 voisins
# weights : 'uniform' (tous les voisins ont le même poids) ou 'distance'
# metric : type de distance (euclidienne ou manhattan)
param_grid = {
    'n_neighbors': list(range(1, 31)),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# 3. Configuration de GridSearchCV
# cv=5 : Validation croisée à 5 plis
# scoring='f1' : On optimise le F1-score car tes données sont déséquilibrées (70/30)
grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='f1', verbose=1)

# 4. Entraînement avec recherche des meilleurs paramètres
print("\n--- Recherche des meilleurs paramètres KNN ---")
grid_search.fit(X_train_scaled, y_train)

# 5. Affichage des résultats
print(f"Meilleurs paramètres trouvés : {grid_search.best_params_}")
print(f"Meilleur score de validation (F1) : {grid_search.best_score_:.4f}")

# 6. Évaluation sur le jeu de test avec le meilleur modèle
best_knn = grid_search.best_estimator_
y_pred = best_knn.predict(X_test_scaled)

print("\n--- Rapport de Classification (Meilleur KNN) ---")
print(classification_report(y_test, y_pred))

# 7. Affichage de la matrice de confusion
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Matrice de Confusion - KNN Optimisé')
plt.xlabel('Prédictions')
plt.ylabel('Vrai labels')
plt.show()
"""
"""
# SVM

# 1. Définition du modèle (SVC pour classification)
# On utilise class_weight='balanced' car ton dataset est à 70/30
svm_model = SVC(class_weight='balanced', random_state=42)

# 2. Grille de paramètres
# C : petites valeurs = marge large, grandes valeurs = marge étroite
# gamma : 'scale' est souvent un bon point de départ
param_grid_svm = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.001],
    'kernel': ['rbf', 'poly', 'sigmoid']
}

# 3. GridSearchCV
# On garde scoring='f1' pour privilégier la détection des mauvais crédits
grid_svm = GridSearchCV(svm_model, param_grid_svm, cv=5, scoring='f1', verbose=1)

print("\n--- Recherche des meilleurs paramètres SVM ---")
grid_svm.fit(X_train_scaled, y_train)

# 4. Meilleurs résultats
print(f"Meilleurs paramètres SVM : {grid_svm.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_svm.best_score_:.4f}")

# 5. Évaluation finale
y_pred_svm = grid_svm.predict(X_test_scaled)

print("\n--- Rapport de Classification (SVM Optimisé) ---")
print(classification_report(y_test, y_pred_svm))

print(f"Score F1 SVM : {grid_svm.best_score_:.4f}")
"""


# Régression Logistique
# 1. Définition du modèle
# Nous utilisons encore class_weight='balanced' à cause du ratio 70/30
log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

# 2. Grille de paramètres
# On teste différentes forces de régularisation (C) et les deux types de pénalité
param_grid_lr = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],  # 'liblinear' est nécessaire pour la pénalité l1
}

# 3. GridSearchCV
grid_lr = GridSearchCV(log_reg, param_grid_lr, cv=5, scoring="f1", verbose=1)

print("\n--- Recherche des meilleurs paramètres Régression Logistique ---")
grid_lr.fit(X_train_scaled, y_train)

# 4. Résultats
print(f"Meilleurs paramètres LogReg : {grid_lr.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_lr.best_score_:.4f}")

# 5. Évaluation finale
y_pred_lr = grid_lr.predict(X_test_scaled)

print("\n--- Rapport de Classification (Régression Logistique) ---")
print(classification_report(y_test, y_pred_lr))

# grid_lr est ton GridSearchCV déjà entraîné
best_model = grid_lr.best_estimator_

# Sauvegarde
joblib.dump(best_model, "logreg_best.pkl")
print("Modèle sauvegardé sous 'logreg_best.pkl'")


print(df[" Personal_Status_Sex"].value_counts())

# Taux d'acceptation par groupe
acceptance_rate = df.groupby(" Personal_Status_Sex")[" Credit_Risk_Target"].mean()

print("\nTaux d'acceptation du crédit par groupe :")
print(acceptance_rate)

acceptance_rate.plot(kind="bar")

bias_ratio = acceptance_rate.min() / acceptance_rate.max()

print("\nBias ratio :", bias_ratio)

plt.title("Taux d'acceptation du crédit par groupe (Personal_Status_Sex)")
plt.xlabel("Groupe")
plt.ylabel("Taux d'acceptation")
plt.show()

# =========================
# Analyse du biais de genre
# =========================

# On récupère le groupe depuis le jeu de test
bias_df = pd.DataFrame(
    {"group": X_test[" Personal_Status_Sex"], "true": y_test, "pred": y_pred_lr}
)

# taux d'acceptation du modèle
acceptance_rate_model = bias_df.groupby("group")["pred"].mean()

print("\nTaux d'acceptation du modèle par groupe :")
print(acceptance_rate_model)

# Graphique du taux d'acceptation du modèle
acceptance_rate_model.plot(kind="bar")

plt.title("Taux d'acceptation du modèle par groupe (Personal_Status_Sex)")
plt.xlabel("Groupe")
plt.ylabel("Taux d'acceptation du modèle")
plt.show()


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


sensitive_feature = X_test[" Personal_Status_Sex"]

DPD, DI, EOD, PE = fairness_metrics(y_test, y_pred_lr, sensitive_feature)

print("\n===== FAIRNESS METRICS =====")
print("Demographic Parity Difference (DPD):", round(DPD, 4))
print("Disparate Impact (DI):", round(DI, 4))
print("Equal Opportunity Difference (EOD):", round(EOD, 4))
print("Predictive Equality:", round(PE, 4))

"""
Taux d'acceptation du crédit par groupe :
 Personal_Status_Sex
1    0.600000
2    0.648387
3    0.733577
4    0.728261
Name:  Credit_Risk_Target, dtype: float64


Bias ratio : 0.8179104477611939


Taux d'acceptation du modèle par groupe :
group
1    0.615385
2    0.419355
3    0.660377
4    0.631579
Name: pred, dtype: float64
"""


"""
# Réseau de Neurones (MLP)
# 1. Définition du modèle
# On augmente max_iter pour laisser au réseau le temps de converger
mlp = MLPClassifier(max_iter=2000, random_state=42)

# 2. Grille de paramètres
# (10,) signifie 1 couche de 10 neurones
# (10, 5) signifie 2 couches (une de 10, une de 5)
param_grid_mlp = {
    'hidden_layer_sizes': [(10,), (20,), (10, 5)],
    'activation': ['tanh', 'relu'],
    'solver': ['lbfgs', 'adam'],
    'alpha': [0.0001, 0.01, 0.1],
}

# 3. GridSearchCV
grid_mlp = GridSearchCV(mlp, param_grid_mlp, cv=5, scoring='f1', verbose=1)

print("\n--- Recherche des meilleurs paramètres Réseau de Neurones (MLP) ---")
grid_mlp.fit(X_train_scaled, y_train)

# 4. Résultats
print(f"Meilleurs paramètres MLP : {grid_mlp.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_mlp.best_score_:.4f}")

# 5. Évaluation finale
y_pred_mlp = grid_mlp.predict(X_test_scaled)

print("\n--- Rapport de Classification (MLP Optimisé) ---")
print(classification_report(y_test, y_pred_mlp))
"""

"""
# Deep Learning avec TensorFlow/Keras
# 1. Construction du modèle
model = keras.models.Sequential([
    # Première couche cachée (Entrée)
    keras.layers.Dense(32, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    keras.layers.Dropout(0.2), # On désactive 20% des neurones pour éviter l'overfitting

    # Deuxième couche cachée
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dropout(0.2),
    
    # Couche de sortie (Sigmoid pour classification binaire)
    keras.layers.Dense(1, activation='sigmoid')
])

# 2. Compilation
model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# 3. Entraînement
# epochs=100 : le nombre de passages sur les données
# batch_size=32 : on traite les données par petits groupes
print("\n--- Entraînement du Deep Learning ---")
history = model.fit(X_train_scaled, y_train, 
                    epochs=100, 
                    batch_size=32, 
                    validation_split=0.2, 
                    verbose=0)

# 4. Évaluation
y_pred_dl = (model.predict(X_test_scaled) > 0.5).astype("int32")
print("\n--- Rapport de Classification (Deep Learning) ---")
print(classification_report(y_test, y_pred_dl))
"""

"""
# -----------------------------
# Decision Tree (sans scaling)
# -----------------------------
dt = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"  # utile car ta cible est 70/30
)

# Grille d'hyperparamètres (simple mais efficace)
param_grid_dt = {
    "max_depth": [None, 2, 3, 4, 5, 6, 8, 10],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "criterion": ["gini", "entropy"]
}

grid_dt = GridSearchCV(
    dt,
    param_grid_dt,
    cv=5,
    scoring="f1",   # tu optimises F1 comme dans tes autres modèles
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres Decision Tree ---")
grid_dt.fit(X_train, y_train)  #  ICI : pas de scaled

print(f"Meilleurs paramètres Decision Tree : {grid_dt.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_dt.best_score_:.4f}")

best_dt = grid_dt.best_estimator_
y_pred_dt = best_dt.predict(X_test)  #  ICI : pas de scaled

print("\n--- Rapport de Classification (Decision Tree) ---")
print(classification_report(y_test, y_pred_dt))

# Matrice de confusion
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - Decision Tree")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()

# (Optionnel) Visualiser l'arbre (attention: peut être grand si max_depth=None)
plt.figure(figsize=(18, 8))
plot_tree(
    best_dt,
    feature_names=X.columns,
    class_names=["0", "1"],
    filled=True,
    rounded=True,
    max_depth=3  # affiche seulement les 3 premiers niveaux pour rester lisible
)
plt.title("Decision Tree (vue partielle, profondeur=3)")
plt.show()
"""

"""
# -----------------------------
# Random Forest (sans scaling)
# -----------------------------
rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Grille d'hyperparamètres raisonnable pour ton dataset (1000 lignes)
param_grid_rf = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2"]
}

grid_rf = GridSearchCV(
    rf,
    param_grid_rf,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres Random Forest ---")
grid_rf.fit(X_train, y_train)   # ✅ sans scaling

print(f"Meilleurs paramètres Random Forest : {grid_rf.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_rf.best_score_:.4f}")

best_rf = grid_rf.best_estimator_

# Évaluation sur le jeu de test
y_pred_rf = best_rf.predict(X_test)

print("\n--- Rapport de Classification (Random Forest) ---")
print(classification_report(y_test, y_pred_rf))

# Matrice de confusion
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - Random Forest")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
# -----------------------------
# Gradient Boosting (sans scaling)
# -----------------------------
gb = GradientBoostingClassifier(random_state=42)

# Grille d'hyperparamètres (raisonnable pour 1000 lignes)
param_grid_gb = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5]
}

grid_gb = GridSearchCV(
    gb,
    param_grid_gb,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres Gradient Boosting ---")
grid_gb.fit(X_train, y_train)   # sans scaling

print(f"Meilleurs paramètres Gradient Boosting : {grid_gb.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_gb.best_score_:.4f}")

best_gb = grid_gb.best_estimator_

# Évaluation sur le test
y_pred_gb = best_gb.predict(X_test)

print("\n--- Rapport de Classification (Gradient Boosting) ---")
print(classification_report(y_test, y_pred_gb))

# Matrice de confusion
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_gb), annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - Gradient Boosting")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
# -----------------------------
# XGBoost (sans scaling)
# -----------------------------
# Calcul du ratio de classes pour scale_pos_weight
# classe 0 = mauvais crédit, classe 1 = bon crédit
neg, pos = y_train.value_counts()[0], y_train.value_counts()[1]
scale_pos_weight = neg / pos

print(f"scale_pos_weight = {scale_pos_weight:.2f}")


xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    n_jobs=-1
)

# Grille d'hyperparamètres (adaptée à 1000 lignes)
param_grid_xgb = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "gamma": [0, 0.1, 0.3],
}

grid_xgb = GridSearchCV(
    xgb,
    param_grid_xgb,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres XGBoost ---")
grid_xgb.fit(X_train, y_train)   # ✅ sans scaling

print(f"Meilleurs paramètres XGBoost : {grid_xgb.best_params_}")
print(f"Meilleur score F1 (Validation) : {grid_xgb.best_score_:.4f}")

best_xgb = grid_xgb.best_estimator_

y_pred_xgb = best_xgb.predict(X_test)

print("\n--- Rapport de Classification (XGBoost) ---")
print(classification_report(y_test, y_pred_xgb))

# Matrice de confusion
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_xgb), annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - XGBoost")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""


"""
# --- KNN avec SMOTE ---


# 2) Modèle KNN
knn = KNeighborsClassifier()

# 3) Grille de paramètres
param_grid = {
    'n_neighbors': list(range(1, 31)),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# 4) GridSearch sur les données SMOTE (pas sur le test)
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=5,
    scoring='f1',   # ou 'f1_macro' si tu veux équilibrer l'importance des classes
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres KNN (avec SMOTE) ---")
grid_search.fit(X_train_smote, y_train_smote)

print(f"Meilleurs paramètres trouvés : {grid_search.best_params_}")
print(f"Meilleur score de validation : {grid_search.best_score_:.4f}")

# 5) Évaluation sur le jeu de test (non-SMOTE)
best_knn = grid_search.best_estimator_
y_pred = best_knn.predict(X_test_scaled)

print("\n--- Rapport de Classification (KNN + SMOTE) ---")
print(classification_report(y_test, y_pred))

print("\n--- Matrice de confusion (KNN + SMOTE) ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Option plot (si tu veux garder seaborn pour l'affichage uniquement)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Matrice de Confusion - KNN + SMOTE')
plt.xlabel('Prédictions')
plt.ylabel('Vrais labels')
plt.show()
"""

"""
# =========================
# KNN + ADASYN + GridSearch
# =========================

adasyn = ADASYN(random_state=42)
X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_scaled, y_train)

# 2) KNN + grille
knn = KNeighborsClassifier()
param_grid = {
    'n_neighbors': list(range(1, 31)),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

# 3) GridSearch sur le train ADASYN
grid_search = GridSearchCV(
    knn,
    param_grid,
    cv=5,
    scoring='f1',     # ou 'f1_macro'
    verbose=1,
    n_jobs=-1
)

print("\n--- Recherche des meilleurs paramètres KNN (avec ADASYN) ---")
grid_search.fit(X_train_adasyn, y_train_adasyn)

print("Meilleurs paramètres :", grid_search.best_params_)
print("Meilleur score CV :", grid_search.best_score_)

# 4) Test sur le vrai test set (non sur-échantillonné)
best_knn = grid_search.best_estimator_
y_pred = best_knn.predict(X_test_scaled)

print("\n--- Rapport de classification (KNN + ADASYN) ---")
print(classification_report(y_test, y_pred))

print("\n--- Matrice de confusion (KNN + ADASYN) ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Matrice de Confusion - KNN + ADASYN')
plt.xlabel('Prédictions')
plt.ylabel('Vrais labels')
plt.show()
"""


"""
# =========================
# SVM + SMOTE + GridSearch
# =========================


pipe_smote_svm = Pipeline(steps=[
    ("smote", SMOTE(random_state=42)),
    ("svm", SVC(random_state=42))
])

param_grid_svm = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.01, 0.001],
    "svm__kernel": ["rbf", "poly", "sigmoid"],
    # Optionnel : tester l'effet de balanced en plus de SMOTE
    "svm__class_weight": [None, "balanced"]
}

grid_svm_smote = GridSearchCV(
    estimator=pipe_smote_svm,
    param_grid=param_grid_svm,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise"   # utile pour debug si ça recasse
)

print("\n--- Recherche des meilleurs paramètres SVM + SMOTE ---")
grid_svm_smote.fit(X_train_scaled, y_train)

print("Meilleurs paramètres :", grid_svm_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_svm_smote.best_score_:.4f}")

y_pred = grid_svm_smote.predict(X_test_scaled)

print("\n--- Rapport de Classification (SVM + SMOTE) ---")
print(classification_report(y_test, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))
"""

"""
pipe_adasyn_svm = Pipeline(
    steps=[("adasyn", ADASYN(random_state=42)), ("svm", SVC(random_state=42))]
)

param_grid_svm = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.01, 0.001],
    "svm__kernel": ["rbf", "poly", "sigmoid"],
    "svm__class_weight": [None, "balanced"],
}

grid_svm_adasyn = GridSearchCV(
    estimator=pipe_adasyn_svm,
    param_grid=param_grid_svm,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres SVM + ADASYN ---")
grid_svm_adasyn.fit(X_train_scaled, y_train)

print("Meilleurs paramètres :", grid_svm_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_svm_adasyn.best_score_:.4f}")

y_pred = grid_svm_adasyn.predict(X_test_scaled)

print("\n--- Rapport de Classification (SVM + ADASYN) ---")
print(classification_report(y_test, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# Après ton grid_svm_adasyn.fit(...)
best_svm_model = grid_svm_adasyn.best_estimator_

# Sauvegarde du pipeline complet (inclut le scaler si présent, ADASYN et le SVM)
joblib.dump(best_svm_model, "svm_adasyn_credit_model.pkl")
print("Modèle sauvegardé avec succès.")
"""
"""
# =========================
# LogReg + SMOTE + GridSearch
# =========================

pipe_lr_smote = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("lr", LogisticRegression(max_iter=1000, random_state=42))
])

param_grid_lr = {
    "lr__C": [0.01, 0.1, 1, 10, 100],
    "lr__penalty": ["l1", "l2"],
    "lr__solver": ["liblinear"],
    "lr__class_weight": [None, "balanced"]
}

grid_lr_smote = GridSearchCV(
    pipe_lr_smote,
    param_grid_lr,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres LogReg + SMOTE ---")
grid_lr_smote.fit(X_train_scaled, y_train)

print("Meilleurs paramètres :", grid_lr_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_lr_smote.best_score_:.4f}")

y_pred_lr_smote = grid_lr_smote.predict(X_test_scaled)

print("\n--- Rapport de Classification (LogReg + SMOTE) ---")
print(classification_report(y_test, y_pred_lr_smote))
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred_lr_smote))
"""

"""
pipe_lr_adasyn = Pipeline(
    [
        ("adasyn", ADASYN(random_state=42)),
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

param_grid_lr = {
    "lr__C": [0.01, 0.1, 1, 10, 100],
    "lr__penalty": ["l2"],
    "lr__solver": ["liblinear"],
    "lr__class_weight": [None, "balanced"],
}

grid_lr_adasyn = GridSearchCV(
    pipe_lr_adasyn,
    param_grid_lr,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres LogReg + ADASYN ---")
grid_lr_adasyn.fit(X_train_scaled, y_train)
# Meilleur modèle
best_model = grid_lr_adasyn.best_estimator_

# Sauvegarde pour IFU
joblib.dump(best_model, "logreg_adasyn_best.pkl")
print("\nModèle sauvegardé : logreg_adasyn_best.pkl")

print("Meilleurs paramètres :", grid_lr_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_lr_adasyn.best_score_:.4f}")

y_pred_lr_adasyn = grid_lr_adasyn.predict(X_test_scaled)

print("\n--- Rapport de Classification (LogReg + ADASYN) ---")
print(classification_report(y_test, y_pred_lr_adasyn))
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred_lr_adasyn))
"""

"""
# =========================
# MLP + SMOTE + GridSearch
# =========================

pipe_mlp_smote = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("mlp", MLPClassifier(max_iter=2000, random_state=42))
])

param_grid_mlp = {
    "mlp__hidden_layer_sizes": [(10,), (20,), (10, 5)],
    "mlp__activation": ["tanh", "relu"],
    "mlp__solver": ["lbfgs", "adam"],
    "mlp__alpha": [0.0001, 0.01, 0.1]
}

grid_mlp_smote = GridSearchCV(
    estimator=pipe_mlp_smote,
    param_grid=param_grid_mlp,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,            # passe à -1 quand tout marche
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres MLP + SMOTE ---")
grid_mlp_smote.fit(X_train_scaled, y_train)

print("Meilleurs paramètres :", grid_mlp_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_mlp_smote.best_score_:.4f}")

y_pred_mlp_smote = grid_mlp_smote.predict(X_test_scaled)

print("\n--- Rapport de Classification (MLP + SMOTE) ---")
print(classification_report(y_test, y_pred_mlp_smote))
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred_mlp_smote))
"""


"""
pipe_mlp_adasyn = Pipeline([
    ("adasyn", ADASYN(random_state=42)),
    ("mlp", MLPClassifier(max_iter=2000, random_state=42))
])

param_grid_mlp = {
    "mlp__hidden_layer_sizes": [(10,), (20,), (10, 5)],
    "mlp__activation": ["tanh", "relu"],
    "mlp__solver": ["lbfgs", "adam"],
    "mlp__alpha": [0.0001, 0.01, 0.1]
}

grid_mlp_adasyn = GridSearchCV(
    estimator=pipe_mlp_adasyn,
    param_grid=param_grid_mlp,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres MLP + ADASYN ---")
grid_mlp_adasyn.fit(X_train_scaled, y_train)

print("Meilleurs paramètres :", grid_mlp_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_mlp_adasyn.best_score_:.4f}")

y_pred_mlp_adasyn = grid_mlp_adasyn.predict(X_test_scaled)

print("\n--- Rapport de Classification (MLP + ADASYN) ---")
print(classification_report(y_test, y_pred_mlp_adasyn))
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred_mlp_adasyn))
"""

"""
# =========================
# XGBoost + SMOTE + GridSearch
# =========================

pipe_xgb_smote = Pipeline(steps=[
    ("smote", SMOTE(random_state=42)),
    ("xgb", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
        # Option B si tu veux forcer l'équilibre côté poids :
        # scale_pos_weight=1.0
    ))
])

param_grid_xgb = {
    "xgb__n_estimators": [100, 200, 300],
    "xgb__max_depth": [3, 4, 5],
    "xgb__learning_rate": [0.01, 0.05, 0.1],
    "xgb__subsample": [0.8, 1.0],
    "xgb__colsample_bytree": [0.8, 1.0],
    "xgb__gamma": [0, 0.1, 0.3],
}

grid_xgb_smote = GridSearchCV(
    estimator=pipe_xgb_smote,
    param_grid=param_grid_xgb,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,            # mets -1 après si tout est stable
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres XGBoost + SMOTE ---")
grid_xgb_smote.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_xgb_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_xgb_smote.best_score_:.4f}")

y_pred_xgb_smote = grid_xgb_smote.predict(X_test)

print("\n--- Rapport de Classification (XGBoost + SMOTE) ---")
print(classification_report(y_test, y_pred_xgb_smote))

cm = confusion_matrix(y_test, y_pred_xgb_smote)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - XGBoost + SMOTE")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
pipe_xgb_adasyn = Pipeline(steps=[
    ("adasyn", ADASYN(random_state=42)),
    ("xgb", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
        # Option B :
        # scale_pos_weight=1.0
    ))
])

param_grid_xgb = {
    "xgb__n_estimators": [100, 200, 300],
    "xgb__max_depth": [3, 4, 5],
    "xgb__learning_rate": [0.01, 0.05, 0.1],
    "xgb__subsample": [0.8, 1.0],
    "xgb__colsample_bytree": [0.8, 1.0],
    "xgb__gamma": [0, 0.1, 0.3],
}

grid_xgb_adasyn = GridSearchCV(
    estimator=pipe_xgb_adasyn,
    param_grid=param_grid_xgb,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=1,
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres XGBoost + ADASYN ---")
grid_xgb_adasyn.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_xgb_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_xgb_adasyn.best_score_:.4f}")

y_pred_xgb_adasyn = grid_xgb_adasyn.predict(X_test)

print("\n--- Rapport de Classification (XGBoost + ADASYN) ---")
print(classification_report(y_test, y_pred_xgb_adasyn))

cm = confusion_matrix(y_test, y_pred_xgb_adasyn)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - XGBoost + ADASYN")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
# =========================
# Decision Tree + SMOTE + GridSearch (sans scaling)
# =========================


pipe_dt_smote = Pipeline(steps=[
    ("smote", SMOTE(random_state=42)),
    ("dt", DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

param_grid_dt = {
    "dt__max_depth": [None, 2, 3, 4, 5, 6, 8, 10],
    "dt__min_samples_split": [2, 5, 10, 20],
    "dt__min_samples_leaf": [1, 2, 5, 10],
    "dt__criterion": ["gini", "entropy"]
}

grid_dt_smote = GridSearchCV(
    estimator=pipe_dt_smote,
    param_grid=param_grid_dt,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres Decision Tree + SMOTE ---")
grid_dt_smote.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_dt_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_dt_smote.best_score_:.4f}")

y_pred_dt_smote = grid_dt_smote.predict(X_test)

print("\n--- Rapport de Classification (Decision Tree + SMOTE) ---")
print(classification_report(y_test, y_pred_dt_smote))

cm = confusion_matrix(y_test, y_pred_dt_smote)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - Decision Tree + SMOTE")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()

# (Optionnel) Visualiser l'arbre (attention: peut être grand si max_depth=None)
best_dt_smote = grid_dt_smote.best_estimator_.named_steps["dt"]

plt.figure(figsize=(18, 8))
plot_tree(
    best_dt_smote,
    feature_names=X.columns,   # si X est un DataFrame
    class_names=["0", "1"],
    filled=True,
    rounded=True,
    max_depth=3
)
plt.title("Decision Tree + SMOTE (vue partielle, profondeur=3)")
plt.show()
"""

"""
# =========================
# Decision Tree + ADASYN + GridSearch (sans scaling)
# =========================

pipe_dt_adasyn = Pipeline(
    steps=[
        ("adasyn", ADASYN(random_state=42)),
        ("dt", DecisionTreeClassifier(random_state=42, class_weight="balanced")),
    ]
)
param_grid_dt = {
    "dt__max_depth": [None, 2, 3, 4, 5, 6, 8, 10],
    "dt__min_samples_split": [2, 5, 10, 20],
    "dt__min_samples_leaf": [1, 2, 5, 10],
    "dt__criterion": ["gini", "entropy"],
}

grid_dt_adasyn = GridSearchCV(
    estimator=pipe_dt_adasyn,
    param_grid=param_grid_dt,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres Decision Tree + ADASYN ---")
grid_dt_adasyn.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_dt_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_dt_adasyn.best_score_:.4f}")

y_pred_dt_adasyn = grid_dt_adasyn.predict(X_test)

print("\n--- Rapport de Classification (Decision Tree + ADASYN) ---")
print(classification_report(y_test, y_pred_dt_adasyn))

cm = confusion_matrix(y_test, y_pred_dt_adasyn)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de Confusion - Decision Tree + ADASYN")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()

# (Optionnel) Visualiser l'arbre
best_dt_adasyn = grid_dt_adasyn.best_estimator_.named_steps["dt"]

plt.figure(figsize=(18, 8))
plot_tree(
    best_dt_adasyn,
    feature_names=X.columns,  # si X est un DataFrame
    class_names=["0", "1"],
    filled=True,
    rounded=True,
    max_depth=3,
)
plt.title("Decision Tree + ADASYN (vue partielle, profondeur=3)")
plt.show()
"""

"""
# =========================
# Random Forest + SMOTE + GridSearch (sans scaling)
# =========================

pipe_rf_smote = Pipeline(steps=[
    ("smote", SMOTE(random_state=42)),
    ("rf", RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

param_grid_rf = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [None, 5, 10, 15],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 5],
    "rf__max_features": ["sqrt", "log2"]
}

grid_rf_smote = GridSearchCV(
    estimator=pipe_rf_smote,
    param_grid=param_grid_rf,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise"
)

print("\n--- Recherche des meilleurs paramètres Random Forest + SMOTE ---")
grid_rf_smote.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_rf_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_rf_smote.best_score_:.4f}")

y_pred_rf_smote = grid_rf_smote.predict(X_test)

print("\n--- Rapport de Classification (Random Forest + SMOTE) ---")
print(classification_report(y_test, y_pred_rf_smote))

cm = confusion_matrix(y_test, y_pred_rf_smote)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de Confusion - Random Forest + SMOTE")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
# =========================
# Random Forest + ADASYN + GridSearch (sans scaling)
# =========================

pipe_rf_adasyn = Pipeline(
    steps=[
        ("adasyn", ADASYN(random_state=42)),
        (
            "rf",
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
        ),
    ]
)
param_grid_rf = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [None, 5, 10, 15],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 5],
    "rf__max_features": ["sqrt", "log2"],
}
grid_rf_adasyn = GridSearchCV(
    estimator=pipe_rf_adasyn,
    param_grid=param_grid_rf,  # même grille
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres Random Forest + ADASYN ---")
grid_rf_adasyn.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_rf_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_rf_adasyn.best_score_:.4f}")

y_pred_rf_adasyn = grid_rf_adasyn.predict(X_test)

print("\n--- Rapport de Classification (Random Forest + ADASYN) ---")
print(classification_report(y_test, y_pred_rf_adasyn))

cm = confusion_matrix(y_test, y_pred_rf_adasyn)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de Confusion - Random Forest + ADASYN")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""

"""
# =========================
# Gradient Boosting + SMOTE + GridSearch (sans scaling)
# =========================


pipe_gb_smote = Pipeline(
    steps=[
        ("smote", SMOTE(random_state=42)),
        ("gb", GradientBoostingClassifier(random_state=42)),
    ]
)

param_grid_gb = {
    "gb__n_estimators": [100, 200, 300],
    "gb__learning_rate": [0.01, 0.05, 0.1],
    "gb__max_depth": [2, 3, 4],
    "gb__subsample": [0.8, 1.0],
    "gb__min_samples_split": [2, 5, 10],
    "gb__min_samples_leaf": [1, 2, 5],
}

grid_gb_smote = GridSearchCV(
    estimator=pipe_gb_smote,
    param_grid=param_grid_gb,
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres Gradient Boosting + SMOTE ---")
grid_gb_smote.fit(X_train, y_train)  # sans scaling

print("Meilleurs paramètres :", grid_gb_smote.best_params_)
print(f"Meilleur score F1 (CV) : {grid_gb_smote.best_score_:.4f}")

y_pred_gb_smote = grid_gb_smote.predict(X_test)

print("\n--- Rapport de Classification (Gradient Boosting + SMOTE) ---")
print(classification_report(y_test, y_pred_gb_smote))

cm = confusion_matrix(y_test, y_pred_gb_smote)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de Confusion - Gradient Boosting + SMOTE")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""
"""
# =========================
# Gradient Boosting + ADASYN + GridSearch (sans scaling)
# =========================

pipe_gb_adasyn = Pipeline(
    steps=[
        ("adasyn", ADASYN(random_state=42)),
        ("gb", GradientBoostingClassifier(random_state=42)),
    ]
)
param_grid_gb = {
    "gb__n_estimators": [100, 200, 300],
    "gb__learning_rate": [0.01, 0.05, 0.1],
    "gb__max_depth": [2, 3, 4],
    "gb__subsample": [0.8, 1.0],
    "gb__min_samples_split": [2, 5, 10],
    "gb__min_samples_leaf": [1, 2, 5],
}
grid_gb_adasyn = GridSearchCV(
    estimator=pipe_gb_adasyn,
    param_grid=param_grid_gb,  # même grille
    cv=5,
    scoring="f1",
    verbose=1,
    n_jobs=-1,
    error_score="raise",
)

print("\n--- Recherche des meilleurs paramètres Gradient Boosting + ADASYN ---")
grid_gb_adasyn.fit(X_train, y_train)

print("Meilleurs paramètres :", grid_gb_adasyn.best_params_)
print(f"Meilleur score F1 (CV) : {grid_gb_adasyn.best_score_:.4f}")

y_pred_gb_adasyn = grid_gb_adasyn.predict(X_test)

print("\n--- Rapport de Classification (Gradient Boosting + ADASYN) ---")
print(classification_report(y_test, y_pred_gb_adasyn))

cm = confusion_matrix(y_test, y_pred_gb_adasyn)
print("\nMatrice de confusion :\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de Confusion - Gradient Boosting + ADASYN")
plt.xlabel("Prédictions")
plt.ylabel("Vrais labels")
plt.show()
"""


"""
# --- appelle de Unlearning ---

# Liste des paliers d'oubli que tu souhaites tester
paliers_oubli = [5, 20, 50, 100]

print("\n--- ANALYSE COMPARATIVE IFU ---")

for n in paliers_oubli:
    # On sélectionne les n premiers indices (ou d'autres indices de ton choix)
    indices_a_oublier = list(range(n))

    print(f"\n>>> Test pour n={n} échantillons à oublier")

    # On lance le processus IFU
    # Le script va charger le modèle original à chaque itération
    # pour garantir que les tests sont indépendants
    run_ifu_process(X_train_scaled, y_train, X_test_scaled, y_test, indices_a_oublier)
"""
