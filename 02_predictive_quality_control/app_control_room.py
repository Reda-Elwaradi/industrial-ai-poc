import streamlit as st
import pandas as pd
import joblib

# Configuration de la page (thème sombre recommandé pour une salle de contrôle)
st.set_page_config(page_title="Industrial AI - Sentinel QC", layout="wide")

# Chargement du modèle
@st.cache_resource
def load_model():
    return joblib.load("sentinel_model.pkl")

modele_xgb = load_model()

st.title("🎛️ AI-Steel Sentinel : Détection Prédictive des Criques")
st.markdown("Surveillance de la ligne de coulée continue en temps réel.")
st.markdown("---")

# Layout en deux colonnes : à gauche l'usine (les capteurs), à droite le cerveau (l'IA)
col_usine, col_ia = st.columns([1, 1.2])

with col_usine:
    st.subheader("🏭 Panneau de Contrôle (Opérateur)")
    st.write("Modifiez les paramètres pour simuler la ligne de production.")
    
    # Sliders imitant les automates de la ligne
    temp_repartiteur = st.slider(
        "🌡️ Température Répartiteur (°C)", 
        min_value=1510, max_value=1580, value=1545, step=1,
        help="Température de l'acier liquide avant cristallisation."
    )
    
    vitesse = st.slider(
        "⚙️ Vitesse d'extraction (m/min)", 
        min_value=1.50, max_value=2.80, value=2.20, step=0.05,
        help="Vitesse à laquelle la brame est tirée vers le bas."
    )
    
    eau_prim = st.slider(
        "💧 Débit Eau Primaire - Lingotière (L/min)", 
        min_value=1100, max_value=1300, value=1200, step=10
    )
    
    eau_sec = st.slider(
        "🚿 Débit Eau Secondaire - Sprays (L/min)", 
        min_value=600, max_value=1050, value=800, step=10,
        help="Refroidissement direct sur l'acier incandescent."
    )

# Préparation de la donnée pour le modèle
input_data = pd.DataFrame({
    'Temp_Repartiteur_C': [temp_repartiteur],
    'Vitesse_Extraction_m_min': [vitesse],
    'Debit_Eau_Primaire_L_min': [eau_prim],
    'Debit_Eau_Secondaire_L_min': [eau_sec]
})





# Prédiction de l'IA (Probabilité de fissure)
probabilite_fissure = modele_xgb.predict_proba(input_data)[0][1] * 100

with col_ia:
    st.subheader("🧠 Diagnostic Intelligence Artificielle")
    
    # Affichage de la jauge de risque
    st.metric("Risque de Choc Thermique (Fissure)", f"{probabilite_fissure:.1f} %")
    
    # Barre de progression visuelle
    st.progress(int(probabilite_fissure) / 100.0)
    
    st.markdown("---")
    
    # Logique d'alerte métier
    if probabilite_fissure < 35:
        st.success("✅ **STATUT : NORMAL**\n\nStabilité thermique optimale. La peau de la billette est saine.")
    elif probabilite_fissure < 70:
        st.warning("⚠️ **STATUT : ATTENTION**\n\nTension thermique en hausse. L'acier commence à subir un stress de surface.")
    else:
        st.error("🚨 **STATUT : DANGER CRITIQUE - FISSURE IMMINENTE**\n\nChoc thermique détecté ! La vitesse d'extraction est trop élevée par rapport à l'intensité du refroidissement secondaire.")
        
        # Prescription de l'IA
        st.markdown("""
        **🛠️ ACTIONS CORRECTIVES RECOMMANDÉES :**
        * 🔽 Réduire la Vitesse d'extraction de 0.15 m/min.
        * *OU* 🔽 Réduire le débit d'eau secondaire d'au moins 50 L/min.
        """)

st.markdown("---")
st.caption("PoC développé par Reda Elwaradi - Basé sur des données industrielles simulées et un algorithme de Gradient Boosting.")