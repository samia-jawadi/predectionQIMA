import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.tree import plot_tree

# Définir le style de tracé pour un aspect professionnel
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def load_data_and_model():
    """Charger le dataset et le modèle entraîné."""
    print("Chargement des données et du modèle...")
    # Chemins supposant que le script est exécuté depuis la racine du projet ou le répertoire du modèle
    # Ajuster en fonction de l'emplacement du script. 
    # Emplacement actuel : c:/Users/Samia/Desktop/cours_3eme_gl/ML/projectML/house_price_pred/model/
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    
    data_path = os.path.join(project_root, "dataset", "train.csv")
    model_path = os.path.join(project_root, "model.pkl")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    df = pd.read_csv(data_path)
    model = joblib.load(model_path)
    
    return df, model

def prepare_data(df):
    """Préparer les données exactement comme le fait train_model.py."""
    print("Préparation des données...")
    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]
    
    # Diviser en utilisant le même random_state que l'entraînement pour s'assurer que nous évaluons sur l'ensemble de Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test

def get_feature_names(pipeline, X):
    """Extraire les noms des caractéristiques du préprocesseur du pipeline."""
    # Accéder à l'étape du préprocesseur
    preprocessor = pipeline.named_steps['preprocessor']
    
    # Obtenir les noms des caractéristiques à partir des transformateurs
    # Note : Cela fonctionne pour scikit-learn >= 1.0
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Solution de repli pour les anciennes versions ou si la méthode n'est pas disponible
        print("Attention : Impossible d'extraire les noms spécifiques des caractéristiques. Utilisation de noms génériques.")
        # Tentative de construction manuelle si nécessaire, mais get_feature_names_out devrait fonctionner
        # basé sur requirements.txt scikit-learn==1.3.0
        feature_names = [f"Feature_{i}" for i in range(preprocessor.transform(X.iloc[:5]).shape[1])]
    
    return feature_names

def plot_feature_importance(model, feature_names, save_dir):
    """Tracer et sauvegarder l'importance des caractéristiques."""
    print("Génération du graphique d'importance des caractéristiques...")
    
    # Obtenir le régresseur du pipeline
    rf_model = model.named_steps['regressor']
    
    # Obtenir les importances
    importances = rf_model.feature_importances_
    
    # Créer un DataFrame pour une meilleure manipulation
    feature_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Trier et prendre les 20 premiers
    top_features = feature_imp_df.sort_values(by='Importance', ascending=False).head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=top_features, hue='Feature', palette='viridis', legend=False)
    plt.title('Top 20 des caractéristiques les plus importantes dans la prédiction du prix des maisons', fontsize=16)
    plt.xlabel('Score d\'importance')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'feature_importance.png'), dpi=300)
    plt.close()

def plot_actual_vs_predicted(y_test, y_pred, save_dir):
    """Tracer les valeurs Réelles vs Prédites."""
    print("Génération du graphique Réel vs Prédit...")
    
    plt.figure(figsize=(10, 10))
    plt.scatter(y_test, y_pred, alpha=0.6, color='b', edgecolors='k')
    
    # Tracer la ligne idéale (y=x)
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Prédiction Idéale')
    
    plt.title('Prix de Vente Réels vs Prédits', fontsize=16)
    plt.xlabel('Prix Réel ($)', fontsize=12)
    plt.ylabel('Prix Prédit ($)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'actual_vs_predicted.png'), dpi=300)
    plt.close()

def plot_residuals(y_test, y_pred, save_dir):
    """Tracer la distribution des résidus et les résidus vs prédits."""
    print("Génération des graphiques de résidus...")
    residuals = y_test - y_pred
    
    # 1. Distribution des Résidus
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True, bins=30, color='purple')
    plt.title('Distribution des erreurs de prédiction (Résidus)', fontsize=16)
    plt.xlabel('Résidu (Réel - Prédit)', fontsize=12)
    plt.ylabel('Fréquence', fontsize=12)
    plt.axvline(x=0, color='r', linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residual_distribution.png'), dpi=300)
    plt.close()
    
    # 2. Résidus vs Prédits (Vérification de l'homoscédasticité)
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.6, color='green', edgecolors='white')
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.title('Résidus vs Valeurs Prédites', fontsize=16)
    plt.xlabel('Prix Prédit ($)', fontsize=12)
    plt.ylabel('Résidus', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residuals_vs_predicted.png'), dpi=300)
    plt.close()

def plot_single_tree(model, feature_names, save_dir):
    """Tracer un seul arbre de décision de la forêt."""
    print("Génération de la visualisation de l'arbre de décision...")
    
    rf_model = model.named_steps['regressor']
    
    # Choisir le premier estimateur/arbre
    single_tree = rf_model.estimators_[0]
    
    plt.figure(figsize=(20, 10))
    plot_tree(single_tree, 
              feature_names=feature_names, 
              filled=True, 
              rounded=True, 
              max_depth=3,  # Limiter la profondeur pour la lisibilité
              fontsize=10)
    plt.title('Visualisation d\'un Arbre de Décision Unique (3 Premières Couches)', fontsize=20)
    plt.savefig(os.path.join(save_dir, 'single_tree_viz.png'), dpi=300)
    plt.close()

def main():
    # Configuration des répertoires
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base_dir, "visualizations")
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        # Charger
        df, model = load_data_and_model()
        
        # Préparer
        X_train, X_test, y_train, y_test = prepare_data(df)
        
        # Prédire
        print("Faire des prédictions sur l'ensemble de Test...")
        y_pred = model.predict(X_test)
        
        # Calculer les Métriques
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"Score R² du Modèle : {r2:.4f}")
        print(f"MAE du Modèle : ${mae:,.2f}")
        
        # Extraire les noms des caractéristiques
        # Nous devons transformer X_train via le préprocesseur pour vérifier que les noms correspondent
        feature_names = get_feature_names(model, X_train)
        
        # Générer des Graphiques
        plot_feature_importance(model, feature_names, save_dir)
        plot_actual_vs_predicted(y_test, y_pred, save_dir)
        plot_residuals(y_test, y_pred, save_dir)
        plot_single_tree(model, feature_names, save_dir)
        
        print(f"\nToutes les visualisations sauvegardées dans : {save_dir}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
