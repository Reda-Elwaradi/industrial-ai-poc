import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# 1. Chargement des données simulées
print("Chargement des données historiques...")
df = pd.read_csv("batch_history.csv")

# 2. Définition des variables d'entrée (Features) et de sortie (Target)
# L'IA n'a le droit de regarder QUE ce que l'opérateur peut contrôler (les quantités)
features = ['Qte_Premium_T', 'Qte_Standard_T', 'Qte_Eco_T', 'Qte_FeMn_T', 'Qte_Coke_T']
X = df[features]
y = df['Conforme_Qualite']

# 3. Séparation en données d'entraînement (80%) et de test (20%)
# On garde 1000 coulées que le modèle n'a jamais vues pour vérifier s'il est vraiment intelligent
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Initialisation et entraînement du modèle XGBoost
print("Entraînement du modèle XGBoost en cours...")
modele_xgb = xgb.XGBClassifier(
    n_estimators=200,        # Nombre d'arbres de décision
    max_depth=4,             # Profondeur des arbres (pas trop profond pour éviter le surapprentissage)
    learning_rate=0.1,       # Vitesse d'apprentissage
    random_state=42,
    eval_metric='logloss'
)

modele_xgb.fit(X_train, y_train)

# 5. Évaluation des performances sur les données de test (l'examen final)
# y_pred = modele_xgb.predict(X_test)






print("\n--- TEST AVEC UN SEUIL DE SÉCURITÉ INDUSTRIEL (80%) ---")
# On récupère la probabilité exacte pour la classe 1 (Conforme)
probabilites = modele_xgb.predict_proba(X_test)[:, 1]

# On impose un seuil de confiance de 80% au lieu des 50% par défaut
seuil_securite = 0.80
y_pred_securise = (probabilites >= seuil_securite).astype(int)

cm_securise = confusion_matrix(y_test, y_pred_securise)
print("Nouvelle Matrice de confusion :")
print(f"Vrais Négatifs (Rebuts bien prédits) : {cm_securise[0][0]}")
print(f"Faux Positifs (DANGER : Rebuts annoncés bons) : {cm_securise[0][1]}")
print(f"Faux Négatifs (Bons annoncés mauvais) : {cm_securise[1][0]}")
print(f"Vrais Positifs (Bons bien prédits) : {cm_securise[1][1]}")






















# print("\n--- PERFORMANCES DU MODÈLE SUR DONNÉES INCONNUES ---")
# # La matrice de confusion est le juge de paix en milieu industriel
# cm = confusion_matrix(y_test, y_pred)
# print("Matrice de confusion :")
# print(f"Vrais Négatifs (Rebuts bien prédits) : {cm[0][0]}")
# print(f"Faux Positifs (DANGER : Rebuts annoncés bons) : {cm[0][1]}")
# print(f"Faux Négatifs (Bons annoncés mauvais) : {cm[1][0]}")
# print(f"Vrais Positifs (Bons bien prédits) : {cm[1][1]}")

print("\nRapport de classification détaillé :")
print(classification_report(y_test, y_pred_securise, target_names=['Non-Conforme', 'Conforme']))

# 6. Sauvegarde du modèle pour l'utiliser dans le Dashboard Streamlit
joblib.dump(modele_xgb, "quality_model.pkl")
print("\nModèle sauvegardé sous le nom 'quality_model.pkl'")

# 7. Bonus : Qu'est-ce que le modèle regarde le plus ? (Feature Importance)
importances = modele_xgb.feature_importances_
print("\n--- IMPORTANCE DES MATIÈRES DANS LA DÉCISION ---")
for feature, importance in zip(features, importances):
    print(f"{feature} : {importance*100:.1f} %")