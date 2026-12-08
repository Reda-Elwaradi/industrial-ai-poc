import pandas as pd

# 1. Charger le jeu de données
df = pd.read_csv("batch_history.csv")

# 2. Afficher les 5 premières lignes pour voir la structure
print("--- Aperçu des 5 premières coulées ---")
print(df.head())

# 3. Afficher un résumé statistique (moyennes, min, max des quantités et coûts)
print("\n--- Résumé statistique des variables ---")
# On arrondit à 2 décimales pour la lisibilité
print(df.describe().round(2))

# 4. Vérifier le taux de conformité global (pourcentage de coulées réussies)
taux_conformite = df['Conforme_Qualite'].mean() * 100
print("\n--- Performance de l'usine simulée ---")
print(f"Taux de conformité global : {taux_conformite:.2f}%")