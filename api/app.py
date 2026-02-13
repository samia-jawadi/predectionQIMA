from flask import Flask, request, jsonify  # Flask pour créer l'API web, request pour les données entrantes, jsonify pour les réponses JSON
from flask_cors import CORS                # CORS pour permettre les requêtes depuis le frontend (navigateur)
import joblib                              # joblib pour charger le modèle ML entraîné (.pkl)
import pandas as pd                        # pandas pour manipuler les données sous forme de DataFrame
import os                                  # os pour interagir avec le système de fichiers (chemins)
import traceback                           # traceback pour imprimer les détails complets des erreurs
import numpy as np                         # numpy pour les opérations numériques avancées

# Initialisation de l'application Flask
app = Flask(__name__)
# Activation de CORS (Cross-Origin Resource Sharing) pour permettre au frontend d'appeler l'API
CORS(app)

print("="*60)
print("API DE PRÉDICTION DE PRIX IMMOBILIER")
print("="*60)

# ======================================================================
# CHARGEMENT DU MODÈLE ET DES RESSOURCES
# ======================================================================
# Cette section s'exécute au démarrage de l'API pour charger le modèle en mémoire une seule fois.
try:
    # 1. Déterminer les chemins absolus des fichiers
    #    __file__ est le chemin de ce script (api/app.py)
    #    os.path.dirname remonte d'un dossier. On le fait deux fois pour aller de api/ -> racine du projet
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 2. Construire les chemins vers les fichiers du modèle
    model_path = os.path.join(project_root, "model.pkl")          # Le modèle entraîné
    feature_info_path = os.path.join(project_root, "feature_info.pkl") # Les métadonnées des caractéristiques
    
    # 3. Afficher les chemins pour le debug
    print(f"Racine du projet : {project_root}")
    print(f"Recherche du modèle à : {model_path}")
    print(f"Recherche des infos caractéristiques à : {feature_info_path}")

    # 4. Vérification critique de l'existence du fichier modèle
    if not os.path.exists(model_path):
        print("❌ ERREUR : Fichier modèle introuvable !")
        print("Fichiers disponibles à la racine du projet :")
        for f in os.listdir(project_root):
            print(f"  - {f}")
        # Arrêter le démarrage si le modèle est absent car l'API serait inutile
        raise FileNotFoundError(f"Fichier modèle introuvable à : {model_path}")
        
    # 5. Chargement du modèle avec joblib
    print("📦 Chargement du modèle...")
    model = joblib.load(model_path)
    print("✅ Modèle chargé avec succès !")
    
    # 6. Chargement des informations sur les caractéristiques (Features)
    feature_info = None
    if os.path.exists(feature_info_path):
        feature_info = joblib.load(feature_info_path)
        print(f"✅ Infos des caractéristiques chargées : {len(feature_info['all_features'])} caractéristiques")
    else:
        # Fallback (secours) si le fichier info est manquant
        print("⚠️ Infos des caractéristiques introuvables, utilisation des valeurs par défaut")
        feature_info = {
            'all_features': ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 
                           'FullBath', 'YearBuilt', 'LotArea', 'BedroomAbvGr', 
                           'TotRmsAbvGrd', 'Fireplaces']
        }
    
    print("="*60)
    
except Exception as e:
    # Capturer et afficher toute erreur survenant pendant le chargement
    print(f"❌ Erreur fatale lors du démarrage : {str(e)}")
    print(traceback.format_exc())
    raise # Relancer l'erreur pour arrêter l'application

# ======================================================================
# FONCTIONS UTILITAIRES
# ======================================================================
def prepare_input_data(input_data):
    """
    Transforme le dictionnaire de données JSON reçu en DataFrame pandas prêt pour le modèle.
    
    Args:
        input_data (dict): Dictionnaire contenant les valeurs des caractéristiques
        
    Returns:
        pd.DataFrame: DataFrame avec une seule ligne contenant les données
    """
    # Créer un DataFrame à partir de l'entrée (transforme le dict en tableau)
    df = pd.DataFrame([input_data])
    
    # S'assurer que toutes les colonnes attendues par le modèle sont présentes
    # Si une colonne manque, on la crée avec None (le modèle gérera l'imputation)
    if feature_info and 'all_features' in feature_info:
        expected_features = feature_info['all_features']
        for feat in expected_features:
            if feat not in df.columns:
                df[feat] = None
    
    return df

# ======================================================================
# POINTS DE TERMINAISON (ENDPOINTS) DE L'API
# ======================================================================

@app.route("/", methods=["GET"])
def home():
    """Route racine : Fournit des informations générales sur l'API."""
    return jsonify({
        "status": "online", # État du service
        "service": "API de Prédiction de Prix Immobilier",
        "endpoints": { # Liste des endpoints disponibles pour l'utilisateur
            "GET /": "Informations de l'API",
            "GET /health": "Vérification de l'état de santé",
            "GET /features": "Lister les caractéristiques attendues",
            "POST /predict": "Prédire le prix de la maison"
        },
        "model_info": {
            "type": "RandomForestRegressor",
            "features_expected": len(feature_info['all_features']) if feature_info else "inconnu"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    """Route de santé : Utilisée par le frontend pour vérifier si l'API est en ligne."""
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "timestamp": pd.Timestamp.now().isoformat()
    })

@app.route("/features", methods=["GET"])
def get_features():
    """Renvoie la liste des caractéristiques que le modèle attend."""
    if feature_info:
        return jsonify({
            "total_features": len(feature_info['all_features']),
            "all_features": feature_info['all_features'],
            "categorical_features": feature_info.get('cat_features', []),
            "numerical_features": feature_info.get('num_features', []),
            "target_column": feature_info.get('target_column', 'SalePrice')
        })
    else:
        return jsonify({"error": "Feature information not available"}), 404

@app.route("/predict", methods=["POST"])
def predict():
    """
    Point de terminaison PRINCIPAL pour prédire le prix.
    Attend un JSON avec les caractéristiques de la maison.
    """
    try:
        # 1. Récupérer les données JSON de la requête POST
        data = request.json
        
        # Validation de base
        if not data:
            return jsonify({
                "success": False,
                "error": "Aucune donnée fournie",
                "message": "Veuillez envoyer des données JSON avec les caractéristiques de la maison"
            }), 400
        
        print(f"📥 Reçu demande de prédiction avec {len(data)} caractéristiques")
        print(f"Caractéristiques reçues : {list(data.keys())}")
        
        # 2. Préparer les données pour le modèle (DataFrame)
        df = prepare_input_data(data)
        
        # 3. Faire la prédiction avec le modèle chargé
        # .predict retourne un tableau, on prend le premier élément [0]
        prediction = model.predict(df)[0]
        
        print(f"📊 Prédiction calculée : ${prediction:,.2f}")
        
        # 4. Construire la réponse standard
        response = {
            "success": True,
            "predicted_price": float(prediction), # Convertir numpy float en float python standard pour JSON
            "predicted_price_formatted": f"${prediction:,.2f}", # Format lisible : $123,456.78
            "input_features_provided": list(data.keys()),
            "message": "Succès"
        }
        
        # 5. Calculer l'importance des caractéristiques (Feature Importance)
        #    Ceci aide l'utilisateur à comprendre QUOI a influencé le prix
        try:
            # Vérifier si le modèle (la partie régresseur du pipeline) a l'attribut feature_importances_
            if hasattr(model.named_steps['regressor'], 'feature_importances_'):
                # Récupérer les scores d'importance bruts (tableau de valeurs 0-1)
                importances = model.named_steps['regressor'].feature_importances_
                
                # Récupérer les noms des caractéristiques
                # Note : Comme nous avons simplifié le pipeline (plus de OneHotEncoder), 
                # les noms des features correspondent directement aux colonnes d'entrée.
                if feature_info and 'all_features' in feature_info:
                    feature_names = feature_info['all_features']
                    
                    # Vérifier que les longueurs correspondent
                    if len(importances) == len(feature_names):
                        # Trier les indices par importance (du moins important au plus important) et prendre les 10 derniers (top 10)
                        top_indices = np.argsort(importances)[-10:][::-1]
                        
                        feature_importance = {}
                        for idx in top_indices:
                            feat_name = str(feature_names[idx])
                            # Stocker l'importance (convertir en float pour JSON)
                            feature_importance[feat_name] = float(importances[idx])
                        
                        # Ajouter au résultat JSON
                        response["feature_importance"] = feature_importance
                    
        except Exception as e:
            # Ne pas faire échouer la prédiction si l'explication échoue, juste logguer l'erreur
            print(f"⚠️ Impossible de calculer l'importance des caractéristiques : {str(e)}")
        
        # 6. Renvoyer la réponse JSON au client
        return jsonify(response)
        
    except Exception as e:
        # Gestion globale des erreurs de prédiction
        print(f"❌ & Erreur de prédiction : {str(e)}")
        print(traceback.format_exc())
        
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Erreur interne lors du traitement de la prédiction."
        }), 500
        
@app.route("/sample", methods=["GET"])
def sample():
    """Fournit un exemple de JSON valide pour tester l'API."""
    sample_data = {
        "OverallQual": 7,
        "GrLivArea": 1500,
        "GarageCars": 2,
        "TotalBsmtSF": 900,
        "FullBath": 2,
        "YearBuilt": 2000,
        "LotArea": 8000,
        "BedroomAbvGr": 3,
        "TotRmsAbvGrd": 6,
        "Fireplaces": 1
    }
    
    return jsonify({
        "sample_input": sample_data,
        "description": "Exemple de données pour tester l'API",
        "note": "Vous pouvez envoyer ce JSON à /predict"
    })

# ======================================================================
# DÉMARRAGE DU SERVEUR
# ======================================================================
if __name__ == "__main__":
    print("\n🚀 Démarrage du serveur API Flask...")
    print("🌐 L'API sera disponible à : http://127.0.0.1:5000")
    print("📚 Documentation de l'API :")
    print("   - GET  /           - Informations")
    print("   - GET  /health     - Santé")
    print("   - POST /predict    - Prédiction")
    print("\n🛑 Appuyez sur CTRL+C pour arrêter le serveur")
    print("="*60)
    
    # Lancer l'application Flask
    # host="0.0.0.0" permet l'accès depuis d'autres machines du réseau
    # debug=True permet le rechargement automatique si le code change
    app.run(debug=True, host="0.0.0.0", port=5000)