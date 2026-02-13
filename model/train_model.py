# Importation des bibliothèques nécessaires pour le pipeline d'apprentissage automatique
import pandas as pd          # Pour la manipulation et l'analyse des données (DataFrames)
import numpy as np           # Pour les opérations numériques et la gestion des tableaux
from sklearn.model_selection import train_test_split  # Pour diviser les données en ensembles d'entraînement et de test
from sklearn.preprocessing import OneHotEncoder      # Pour convertir les données textuelles catégorielles en format numérique
from sklearn.compose import ColumnTransformer        # Pour appliquer différentes transformations à différentes colonnes
from sklearn.pipeline import Pipeline                # Pour enchaîner plusieurs étapes de traitement de données ensemble
from sklearn.ensemble import RandomForestRegressor   # Le modèle d'apprentissage automatique (ensemble d'arbres de décision)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # Métriques d'évaluation
from sklearn.impute import SimpleImputer             # Pour gérer les valeurs manquantes dans les données
import joblib                                        # Pour sauvegarder/charger le modèle entraîné sur le disque
   
# ======================================================================
# 1. CHARGER LE DATASET
# ======================================================================

# Lire les données d'entraînement depuis le fichier CSV
df = pd.read_csv("dataset/train.csv")

# ======================================================================
# 2. PRÉPARER LES CARACTÉRISTIQUES (FEATURES) ET LA VARIABLE CIBLE
# ======================================================================
# X contient les caractéristiques sélectionnées
# y contient la variable cible (SalePrice)
selected_features = [
    "OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", 
    "FullBath", "YearBuilt", "LotArea", "BedroomAbvGr", 
    "TotRmsAbvGrd", "Fireplaces"
]
X = df[selected_features]
y = df["SalePrice"]

# ======================================================================
# 3. CRÉATION ET ENTRAÎNEMENT DU MODÈLE (Structure Simplifiée)
# ======================================================================

# Puisque nous n'avons que des caractéristiques numériques, nous pouvons utiliser un pipeline linéaire simple.
# 1. Imputer : Gère les valeurs manquantes
# 2. Regressor : Le modèle Random Forest

model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),       # Remplacer les manquants par la médiane
    ("regressor", RandomForestRegressor(                 # Le modèle
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

# ======================================================================
# 6. DIVISER LES DONNÉES EN ENSEMBLES D'ENTRAÎNEMENT ET DE TEST
# ======================================================================
# Diviser les caractéristiques et la cible en :
# - Ensemble d'entraînement (80%) : Utilisé pour entraîner/apprendre le modèle
# - Ensemble de test (20%) : Utilisé pour évaluer la performance du modèle sur des données non vues
# random_state=42 assure la même division à chaque fois pour la reproductibilité
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================================================
# 7. ENTRAÎNER LE MODÈLE
# ======================================================================
print("Entraînement du modèle...")
# Adapter le pipeline aux données d'entraînement :
# 1. Prétraiter X_train (imputer les valeurs manquantes, encoder les catégories)
# 2. Entraîner le Random Forest avec les données traitées
model.fit(X_train, y_train)

# ======================================================================
# 8. FAIRE DES PRÉDICTIONS SUR LES DONNÉES DE TEST
# ======================================================================
# Utiliser le modèle entraîné pour prédire les prix des maisons pour l'ensemble de test
# Le pipeline applique automatiquement le même prétraitement aux données de test
y_pred = model.predict(X_test)

# ======================================================================
# 9. ÉVALUER LA PERFORMANCE DU MODÈLE AVEC DES MÉTRIQUES
# ======================================================================

# Erreur Absolue Moyenne (MAE) : Différence absolue moyenne entre les prédictions et les valeurs réelles
# Plus bas est mieux, mesuré dans les mêmes unités que la cible (dollars)
mae = mean_absolute_error(y_test, y_pred)

# Erreur Quadratique Moyenne (MSE) : Différence quadratique moyenne (pénalise davantage les grandes erreurs)
# Plus bas est mieux, mais mesuré en unités au carré
mse = mean_squared_error(y_test, y_pred)

# Racine de l'Erreur Quadratique Moyenne (RMSE) : Racine carrée de la MSE, retour aux unités d'origine
# Métrique d'erreur la plus interprétable, mêmes unités que la cible
rmse = np.sqrt(mse)

# Score R² (Coefficient de Détermination) : Proportion de la variance expliquée par le modèle
# Plage : 0 à 1, plus élevé est mieux
# 0 = le modèle n'explique aucune variance, 1 = le modèle explique toute la variance
r2 = r2_score(y_test, y_pred)

# Afficher les résultats de l'évaluation
print("\n=== Évaluation du Modèle ===")
print(f"MAE: {mae:.2f}")           # Erreur moyenne en dollars
print(f"MSE: {mse:.2f}")           # Erreur au carré
print(f"RMSE: {rmse:.2f}")         # Erreur en dollars (le plus interprétable)
print(f"Score R²: {r2:.4f}")       # Qualité de l'ajustement (échelle 0-1)

# ======================================================================
# 10. SAUVEGARDER LE MODÈLE ENTRAÎNÉ POUR UN USAGE FUTUR
# ======================================================================

# Sauvegarder le pipeline complet (préprocesseur + modèle) sur le disque
# Cela permet de charger et d'utiliser le modèle sans réentraînement
joblib.dump(model, "model.pkl")  # Sérialiser et sauvegarder l'objet modèle
print(f"\nModèle sauvegardé dans : model.pkl")

# Sauvegarder les informations sur les caractéristiques séparément pour référence
# Cela aide à comprendre quelles caractéristiques le modèle attend pendant la prédiction
# Sauvegarder les informations sur les caractéristiques
feature_info = {
    'all_features': list(selected_features),
    'num_features': list(selected_features), # Tout est numérique maintenant
    'cat_features': [] 
}
joblib.dump(feature_info, "feature_info.pkl")
print(f"Informations sur les caractéristiques sauvegardées dans : feature_info.pkl")

# ======================================================================
# 11. AFFICHER LES ATTENTES DU MODÈLE POUR RÉFÉRENCE UTILISATEUR
# ======================================================================
print("\n=== Caractéristiques Attendues ===")
print(f"Total des caractéristiques attendues par le modèle : {len(X.columns)}")  # Combien de caractéristiques le modèle nécessite
print("\n10 premières caractéristiques :")  # Afficher un échantillon de caractéristiques pour référence utilisateur
for i, feat in enumerate(X.columns[:10]):
    print(f"  {i+1}. {feat}")  # Afficher les noms des caractéristiques avec numérotation

# ======================================================================
# CONCEPTS CLÉS EXPLIQUÉS :
# ======================================================================
# 1. Pipeline : Enchaîne les étapes de prétraitement et de modélisation ensemble
#    - Garantit une transformation cohérente des données
#    - Empêche la fuite de données entre les ensembles d'entraînement et de test
#    - Simplifie le déploiement
#
# 2. Random Forest : Algorithme d'apprentissage automatique d'ensemble
#    - Crée plusieurs arbres de décision et fait la moyenne de leurs prédictions
#    - Gère bien les relations non linéaires
#    - Résistant au surapprentissage par rapport aux arbres de décision uniques
#
# 3. One-Hot Encoding : Convertit le texte catégoriel en colonnes binaires
#    Exemple : Quartier ["A", "B", "C"] devient :
#    Quartier_A: [1, 0, 0]
#    Quartier_B: [0, 1, 0]
#    Quartier_C: [0, 0, 1]
#
# 4. Train-Test Split : Critique pour évaluer la performance dans le monde réel
#    - Données d'entraînement : Le modèle apprend des modèles à partir de ceci
#    - Données de test : Le modèle est évalué sur des données non vues à partir de ceci
#    - Une séparation 80/20 est une pratique courante
#
# 5. Métriques d'évaluation :
#    - MAE : Facile à interpréter, mais ne pénalise pas les grandes erreurs
#    - RMSE : Plus sensible aux grandes erreurs, largement utilisé
#    - R² : Montre à quel point le modèle est meilleur que de simplement prédire la moyenne
#
# 6. Sérialisation (joblib.dump) : Sauvegarde les objets Python sur le disque
#    - Préserve les poids entraînés et les paramètres de prétraitement
#    - Permet la réutilisation du modèle sans réentraînement
#    - Essentiel pour le déploiement en production