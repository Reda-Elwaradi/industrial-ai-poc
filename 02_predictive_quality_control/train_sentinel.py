import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# 1. Chargement des données historiques de la coulée
print("Chargement des données capteurs...")
df = pd.read_csv("sensor_history.csv")

# 2. Séparation des variables
features = [
    'Temp_Repartiteur_C', 
    'Vitesse_Extraction_m_min', 
    'Debit_Eau_Primaire_L_min', 
    'Debit_Eau_Secondaire_L_min'
]
X = df[features]
y = df['Fissure_Surface']

# 3. Échantillonnage Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Calcul du poids pour compenser le déséquilibre (88% vs 12%)
# Cela force l'IA à accorder beaucoup plus d'importance à la détection des fissures
ratio_poids = (len(y_train) - sum(y_train)) / sum(y_train)

# 5. Entraînement du modèle XGBoost
print("Entraînement du modèle de détection de fissures...")
modele_xgb = xgb.XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=ratio_poids, # L'amplificateur d'attention
    random_state=42,
    eval_metric='logloss'
)

modele_xgb.fit(X_train, y_train)

# 6. Évaluation sur les 1000 billettes de test
y_pred = modele_xgb.predict(X_test)

print("\n--- PERFORMANCES DE DÉTECTION (TEST) ---")
cm = confusion_matrix(y_test, y_pred)
print("Matrice de confusion :")
print(f"Vrais Négatifs (Billettes saines bien prédites) : {cm[0][0]}")
print(f"Faux Positifs (Fausse Alerte : Saine annoncée fissurée) : {cm[0][1]}")
print(f"Faux Négatifs (DANGER INDUSTRIEL : Fissure ratée) : {cm[1][0]}")
print(f"Vrais Positifs (Fissure bien interceptée) : {cm[1][1]}")

print("\nRapport de classification détaillé :")
print(classification_report(y_test, y_pred, target_names=['Billette Saine', 'Fissure']))

# 7. Sauvegarde du modèle
joblib.dump(modele_xgb, "sentinel_model.pkl")
print("\nModèle sauvegardé sous 'sentinel_model.pkl'")

# 8. Feature Importance
importances = modele_xgb.feature_importances_
print("\n--- IMPORTANCE DES CAPTEURS DANS LA DÉTECTION ---")
for feature, importance in zip(features, importances):
    print(f"{feature} : {importance*100:.1f} %")