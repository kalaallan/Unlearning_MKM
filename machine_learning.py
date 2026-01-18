import pandas as pd    
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC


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

choix = 0

if not df.empty:
  if choix == 0:
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardisation
    # On calcule la moyenne/écart-type sur le TRAIN et on l'applique au TEST
    scaler = StandardScaler()
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Données encodées et standardisées.")
    print(f"Exemple de ligne standardisée : \n{X_train_scaled[0]}")
  else:
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Aucune standardisation appliquée aux données.")
    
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

# KNN
"""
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