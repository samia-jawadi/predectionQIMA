# 6- Rapport Final : Projet QimaAI

**Date** : 15 Décembre 2025
**Projet** : QimaAI - Évaluation Immobilière de Luxe (House Price Prediction)

---

## 1. Introduction et Objectif du Projet

**QimaAI** (« Valeur » en arabe) est un projet d'apprentissage automatique (Machine Learning) visant à prédire avec précision les prix de vente de biens immobiliers résidentiels. 

L'objectif principal est de développer un modèle prédictif performant capable d'estimer la valeur marchande d'une maison en se basant sur ses caractéristiques intrinsèques (surface, qualité, nombre de pièces, année de construction, etc.). Ce projet s'inscrit dans une démarche "FinTech" / "PropTech", offrant une interface utilisateur moderne et luxueuse pour visualiser ces estimations.

Le projet couvre le cycle de vie complet d'une application de Data Science : de l'analyse des données au déploiement d'une application web fonctionnelle.

---

## 2. Description du Jeu de Données

Le modèle a été entraîné sur le célèbre **Ames Housing Dataset**.

*   **Source** : Données immobilières de la ville d'Ames, Iowa.
*   **Taille** : Le jeu d'entraînement contient **1460 entrées**.
*   **Variables** : Le dataset original comprend 79 variables, mais nous avons sélectionné **10 caractéristiques numériques clés** pour optimiser la performance et la simplicité du modèle.
*   **Approche** : Sélection de features basée sur l'importance et la corrélation avec le prix de vente.

### 2.1 Les 10 Caractéristiques Sélectionnées
Le modèle QimaAI utilise **uniquement 10 variables numériques** soigneusement choisies pour leur fort pouvoir prédictif :

1.  **Overall Quality (`OverallQual`)** : Note globale (1-10) des matériaux et de la finition de la maison.
2.  **Living Area (`GrLivArea`)** : Surface habitable au-dessus du sol (en pieds carrés).
3.  **Garage Capacity (`GarageCars`)** : Taille du garage en capacité de voitures.
4.  **Basement Area (`TotalBsmtSF`)** : Surface totale du sous-sol (en pieds carrés).
5.  **Year Built (`YearBuilt`)** : Année de construction d'origine.
6.  **Lot Area (`LotArea`)** : Surface totale du terrain (en pieds carrés).
7.  **Bathrooms (`FullBath`)** : Nombre de salles de bain complètes au-dessus du sol.
8.  **Bedrooms (`BedroomAbvGr`)** : Nombre de chambres au-dessus du sol.
9.  **Total Rooms (`TotRmsAbvGrd`)** : Nombre total de pièces au-dessus du sol (hors salles de bain).
10. **Fireplaces (`Fireplaces`)** : Nombre de cheminées.

### 2.2 Prétraitement des Données
Un prétraitement simple et efficace a été appliqué :
*   **Imputation** : Les valeurs manquantes sont remplacées par la médiane de chaque caractéristique.
*   **Pas d'encodage nécessaire** : Toutes les caractéristiques étant numériques, aucun encodage catégoriel n'est requis.
*   **Simplicité** : Cette approche minimaliste améliore la vitesse d'inférence et la maintenabilité du modèle.


---

---

## 3. Architecture Technique du Projet

### 3.1 Structure des Dossiers
Le projet est organisé de manière modulaire pour séparer clairement la logique de données, le modèle, l'API et l'interface utilisateur.

*   `dataset/` : Contient les données brutes (`train.csv`) et la documentation (`data_description.txt`).
*   `model/` : Scripts pour l'entraînement (`train_model.py`) et la visualisation (`visualize_model.py`). Contient aussi le modèle sérialisé (`model.pkl`).
    *   `visualizations/` : Graphiques générés pour l'analyse.
*   `api/` : Code du serveur backend (`app.py`) gérant les prédictions.
*   `web/` : Interface utilisateur frontend (`index.html`, ressources statiques).
*   `project_root` : Fichiers de configuration (`requirements.txt`, `README.md`).

### 3.2 Stack Technologique
*   **Langage** : Python 3.x
*   **Data Science** : Pandas (manipulation), Numpy (calcul), Scikit-Learn (modélisation).
*   **Backend** : Flask (API REST), Flask-CORS.
*   **Frontend** : HTML5, CSS3 (Design "Glassmorphism"), JavaScript (ES6+).

---

## 4. Modélisation et Justification du Modèle Choisi

### Modèle : Random Forest Regressor

Nous avons choisi l'algorithme **Random Forest** (Forêt Aléatoire) pour la régression.

### Justification :
1.  **Robustesse** : Le Random Forest est un modèle d'ensemble qui combine plusieurs arbres de décision, réduisant ainsi le risque de surapprentissage (overfitting) par rapport à un arbre unique.
2.  **Gestion des données mixtes** : Il gère efficacement à la fois les variables numériques et catégorielles (après encodage).
3.  **Performance sur données tabulaires** : C'est l'un des algorithmes les plus performants pour ce type de données structurées sans nécessiter un réglage excessivement complexe.
4.  **Non-linéarité** : Il capture bien les relations non linéaires complexes entre les caractéristiques (ex: l'impact de la surface sur le prix n'est pas toujours strictement linéaire).

### Pipeline de Traitement :
Le modèle utilise un `Pipeline` Scikit-Learn simplifié comprenant seulement 2 étapes :
1.  **Imputation** : `SimpleImputer(strategy="median")` pour remplir les valeurs manquantes avec la médiane.
2.  **Régresseur** : `RandomForestRegressor` (avec 200 estimateurs, random_state=42).

Cette architecture simplifiée élimine la complexité du `ColumnTransformer` et du `OneHotEncoder`, rendant le modèle plus rapide et plus facile à maintenir tout en conservant d'excellentes performances.

---

## 5. Évaluation du Modèle et Interprétation

Le modèle a été évalué sur un ensemble de test (20% des données initiales) afin de garantir la fiabilité des métriques sur des données non vues.

### Métriques de Performance :

Les résultats suivants ont été obtenus sur l'ensemble de test (20% des données) :

*   **R² (Coefficient de Détermination) : 0.8954**
    *   *Interprétation* : Le modèle explique environ **89.5%** de la variance des prix immobiliers. C'est un score excellent qui démontre une très bonne capacité prédictive, même avec seulement 10 caractéristiques.
*   **MAE (Mean Absolute Error) : 18,314.67 $**
    *   *Interprétation* : En moyenne, les prédictions du modèle s'écartent de **18,315 $** du prix réel. Pour des biens immobiliers valant souvent plusieurs centaines de milliers de dollars, cette marge d'erreur est très acceptable.
*   **RMSE (Root Mean Squared Error) : 28,320.55 $**
    *   *Interprétation* : Cette métrique pénalise davantage les grandes erreurs. Le RMSE légèrement supérieur au MAE indique quelques prédictions avec des erreurs plus importantes, mais reste dans une fourchette acceptable.

### 4.2 Visualisations et Analyse

Pour mieux comprendre les performances et le comportement du modèle, nous avons généré plusieurs graphiques clés (disponibles dans `model/visualizations/`).

#### 1. Prédictions vs Valeurs Réelles
![Prédictions vs Réel](model/visualizations/actual_vs_predicted.png)
*   **Analyse** : Ce graphique montre la corrélation entre les prix prédits et les prix réels. Idéalement, les points devraient s'aligner sur la diagonale rouge. On observe un alignement très fort, confirmant la bonne performance (R² ~0.89), avec quelques dispersions pour les biens très onéreux où le modèle a tendance à légèrement sous-estimer.

#### 2. Importance des Caractéristiques (Feature Importance)
![Importance des Caractéristiques](model/visualizations/feature_importance.png)
*   **Analyse** : Ce graphique identifie les facteurs qui influencent le plus le prix.
    *   **Qualité Globale (OverallQual)** : De loin le facteur le plus déterminant.
    *   **Surface Habitable (GrLivArea)** : La taille de la maison est le second critère majeur.
    *   **Autres facteurs** : La taille du garage, le sous-sol et l'année de construction jouent également un rôle clé.

#### 3. Analyse des Résidus
![Distribution des Résidus](model/visualizations/residual_distribution.png)
*   **Analyse** : Les résidus (erreurs de prédiction) suivent une distribution normale (forme de cloche) centrée sur zéro. Cela indique que le modèle ne commet pas d'erreurs systématiques (biais) et que les erreurs sont aléatoires, ce qui est un signe de bonne santé statistique du modèle.

#### 4. Homoscédasticité (Résidus vs Prédictions)
![Résidus vs Prédictions](model/visualizations/residuals_vs_predicted.png)
*   **Analyse** : Ce graphique vérifie l'hypothèse d'homoscédasticité. Les points sont répartis de manière aléatoire autour de l'axe horizontal, sans former d'entonnoir (ce qui indiquerait une variance d'erreur changeante). Cela valide la stabilité du modèle sur toute la gamme de prix.

#### 5. Visualisation d'un Arbre de Décision
![Arbre de Décision](model/visualizations/single_tree_viz.png)
*   **Analyse** : Cette visualisation montre un seul arbre extrait de la "Forêt Aléatoire". Elle permet d'illustrer la logique de décision : "Si Qualité > 7 et Surface > 1500, alors prix moyen = X". C'est un outil précieux pour l'explicabilité du modèle.

### Conclusion sur la performance :
Avec un R² proche de 0.90, le modèle est fiable pour une utilisation en pré-évaluation ou pour fournir une estimation instantanée aux utilisateurs.

---


---

## 6. Guide d'Utilisation (Installation et Lancement)

Pour tester le projet en local, suivez ces étapes :

1.  **Prérequis** : Avoir Python installé.
2.  **Installation des dépendances** :
    ```bash
    pip install -r requirements.txt
    ```
3.  **Entraînement du modèle** (Optionnel si `model.pkl` existe déjà) :
    ```bash
    python model/train_model.py
    ```
4.  **Lancement de l'API** :
    ```bash
    python api/app.py
    ```
    *Le serveur démarrera sur `http://127.0.0.1:5000`.*
5.  **Lancement de l'Application** :
    *   Ouvrez simplement le fichier `web/index.html` dans votre navigateur web préféré.

---

## 7. Déploiement du Modèle (API + Application Web)

Le projet ne s'arrête pas au notebook ; il est déployé sous forme d'application complète.

### 5.1 API Backend (Flask)
*   Une API RESTful a été construite avec **Flask**.
*   Elle charge le modèle entraîné (`model.pkl`) au démarrage.
*   **Endpoint principal** : `POST /predict`
    *   Reçoit les caractéristiques de la maison en format JSON.
    *   Applique le pipeline de prétraitement.
    *   Renvoie le prix prédit.
*   L'API gère la robustesse : si des données sont manquantes dans la requête, elle impute intelligemment les valeurs par défaut.

### 5.2 Interface Frontend
*   Une interface web moderne et réactive a été développée (HTML5, CSS3, JavaScript).
*   **Design** : Thème sombre, élégant, utilisant des dégradés et du verre ("Glassmorphism") pour évoquer le luxe et la technologie.
*   **Expérience Utilisateur** :
    *   Formulaires intuitifs pour saisir les critères (Surface, Qualité, Année...).
    *   Communication asynchrone (AJAX) avec l'API pour un affichage instantané sans recharger la page.
    *   Indicateur d'état de l'API en temps réel.
    *   **Visualisation de l'importance des caractéristiques** : Après chaque prédiction, l'interface affiche les 10 caractéristiques classées par ordre d'importance avec des barres de progression animées, permettant à l'utilisateur de comprendre quels facteurs ont le plus influencé le prix estimé.
    *   Score de confiance du modèle affiché.

---

## 8. Conclusion et Pistes d’Amélioration

### Conclusion
Le projet **QimaAI** a permis de construire un outil d'évaluation immobilière fonctionnel et performant. L'intégration réussie entre la Data Science (scikit-learn) et le Développement Web (Flask + Modern Frontend) démontre la capacité à transformer des données brutes en un produit utilisable par un client final.

### Pistes d'Amélioration
Pour aller plus loin, nous pourrions envisager :
1.  **Optimisation des Hyperparamètres (GridSearch)** : Affiner les paramètres du Random Forest (profondeur max, min samples split) pour tenter de dépasser les 90% de R².
2.  **Feature Engineering avancé** : Créer de nouvelles variables combinées (ex: Surface totale incluant sous-sol et étage pondérés différemment).
3.  **Déploiement Cloud** : Héberger l'application sur une plateforme comme Render, Heroku ou AWS pour la rendre accessible publiquement.
4.  **Explicabilité** : Intégrer des graphiques SHAP valeurs dans l'interface web pour expliquer *pourquoi* une maison a reçu telle estimation (ex: "+15k car Garage 3 voitures").
