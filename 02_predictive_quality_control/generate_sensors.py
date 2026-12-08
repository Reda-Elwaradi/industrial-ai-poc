import numpy as np
import pandas as pd

# 1. Configuration de la simulation
n_billettes = 5000 
np.random.seed(42)

print("Génération des données capteurs de la coulée continue...")

# 2. Simulation des capteurs (Inputs de la Salle de Contrôle)
# Température dans le répartiteur (Tundish) en °C (Généralement autour de 1530-1560°C)
temp_repartiteur = np.random.normal(loc=1545, scale=8, size=n_billettes)

# Vitesse d'extraction de la billette en mètres/minute
vitesse_extraction = np.random.normal(loc=2.2, scale=0.15, size=n_billettes)

# Débit d'eau primaire (Lingotière) en Litres/minute (Doit être stable)
eau_primaire = np.random.normal(loc=1200, scale=30, size=n_billettes)

# Débit d'eau secondaire (Sprays de refroidissement) en Litres/minute
eau_secondaire = np.random.normal(loc=800, scale=60, size=n_billettes)

# Création du DataFrame de base
df_capteurs = pd.DataFrame({
    'Temp_Repartiteur_C': temp_repartiteur,
    'Vitesse_Extraction_m_min': vitesse_extraction,
    'Debit_Eau_Primaire_L_min': eau_primaire,
    'Debit_Eau_Secondaire_L_min': eau_secondaire
})

# 3. La Logique Métallurgique (La règle cachée)
# On calcule un "Indice de Contrainte Thermique" virtuel (inconnu des opérateurs)
# Plus l'acier sort chaud et vite, plus il faut le refroidir, mais si on le refroidit TROP fort = Choc thermique
# Ratio idéal de refroidissement : Debit Eau Secondaire / Vitesse
ratio_refroidissement = df_capteurs['Debit_Eau_Secondaire_L_min'] / df_capteurs['Vitesse_Extraction_m_min']

# On définit le stress :
# Température élevée + Vitesse élevée + Refroidissement disproportionné = Gros stress
stress_thermique = (
    (df_capteurs['Temp_Repartiteur_C'] - 1530) * 0.5 + 
    (df_capteurs['Vitesse_Extraction_m_min'] * 50) + 
    (ratio_refroidissement * 0.8)
)

# On ajoute le bruit (vibrations de la machine, usure de la lingotière non mesurée)
bruit_machine = np.random.normal(loc=0, scale=15, size=n_billettes)
stress_final = stress_thermique + bruit_machine

# 4. Apparition du défaut (La Cible de l'IA)
# Si le stress dépasse un certain seuil critique, la billette se fissure
seuil_fissure = np.percentile(stress_final, 88) # On calibre pour avoir ~12% de rebuts (taux de non-qualité réaliste/élevé)

df_capteurs['Fissure_Surface'] = (stress_final > seuil_fissure).astype(int)

# 5. Vérification rapide
taux_defauts = df_capteurs['Fissure_Surface'].mean() * 100
print(f"Simulation terminée. Taux de fissures généré : {taux_defauts:.1f} %")

# Export
df_capteurs.to_csv("sensor_history.csv", index=False)
print("Fichier 'sensor_history.csv' sauvegardé.")