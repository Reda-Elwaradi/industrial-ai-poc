import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuration de la page
st.set_page_config(page_title="Industrial AI - Optimisation IA", layout="wide")

# Chargement du modèle XGBoost entraîné
@st.cache_resource
def load_model():
    return joblib.load("quality_model.pkl")

modele_xgb = load_model()

# Titre de l'application
st.title("🏭 AI-Steel Optimizer : Maîtrise des coûts d'enfournement")
st.markdown("---")

# --- BARRE LATÉRALE : SIMULATION DU MARCHÉ (PRIX) ---
st.sidebar.header("📈 Cours des Matières (MAD/Tonne)")
st.sidebar.markdown("Simulez une volatilité du marché pour tester l'IA.")

prix_premium = st.sidebar.slider("Ferraille Premium", 2000, 5000, 3500)
prix_standard = st.sidebar.slider("Ferraille Standard", 1500, 4000, 2800)
prix_eco = st.sidebar.slider("Ferraille Eco", 1000, 3000, 2000)
prix_femn = st.sidebar.slider("Ferro-Manganèse", 8000, 20000, 12000)
prix_coke = st.sidebar.slider("Coke Métallurgique", 1000, 3000, 1500)

# --- RECETTE HUMAINE CLASSIQUE (BASELINE) ---
st.subheader("1️⃣ Recette Standard (Humaine)")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Ferraille Premium", "35.0 T")
col2.metric("Ferraille Standard", "45.0 T")
col3.metric("Ferraille Eco", "30.0 T")
col4.metric("Ferro-Manganèse", "0.5 T")
col5.metric("Coke", "0.5 T")

cout_baseline = (35*prix_premium + 45*prix_standard + 30*prix_eco + 0.5*prix_femn + 0.5*prix_coke)
st.info(f"💰 Coût total de l'enfournement standard : **{cout_baseline:,.2f} MAD**")

st.markdown("---")

# --- MOTEUR D'OPTIMISATION PAR IA ---
st.subheader("2️⃣ Optimisation par Intelligence Artificielle")
st.write("L'IA va tester 10 000 combinaisons et trouver la moins chère respectant >80% de probabilité de conformité.")

if st.button("🚀 Lancer l'optimisation IA", type="primary"):
    with st.spinner('L\'IA calcule 10 000 recettes potentielles...'):
        # 1. Génération de 10 000 recettes (Monte Carlo) autour des valeurs standards
        n_simulations = 10000
        np.random.seed(42)
        
        sim_prem = np.random.uniform(20, 50, n_simulations)
        sim_std = np.random.uniform(30, 60, n_simulations)
        sim_eco = np.random.uniform(10, 45, n_simulations)
        sim_femn = np.random.uniform(0.2, 0.8, n_simulations)
        sim_coke = np.random.uniform(0.3, 0.7, n_simulations)
        
        # Création du DataFrame de simulation
        df_sim = pd.DataFrame({
            'Qte_Premium_T': sim_prem,
            'Qte_Standard_T': sim_std,
            'Qte_Eco_T': sim_eco,
            'Qte_FeMn_T': sim_femn,
            'Qte_Coke_T': sim_coke
        })
        
        # Filtre de bon sens : l'enfournement total doit faire environ 110 tonnes (+/- 5t)
        poids_total = df_sim.sum(axis=1)
        df_sim = df_sim[(poids_total >= 105) & (poids_total <= 115)].copy()
        
        # 2. Prédiction avec le modèle XGBoost (Le Juge)
        probabilites = modele_xgb.predict_proba(df_sim)[:, 1] # Probabilité de conformité
        df_sim['Probabilite_Conforme'] = probabilites
        
        # 3. Calcul des coûts pour chaque recette
        df_sim['Cout_Total'] = (
            df_sim['Qte_Premium_T'] * prix_premium +
            df_sim['Qte_Standard_T'] * prix_standard +
            df_sim['Qte_Eco_T'] * prix_eco +
            df_sim['Qte_FeMn_T'] * prix_femn +
            df_sim['Qte_Coke_T'] * prix_coke
        )
        
        # 4. Le filtre de sécurité industriel (Seuil 80%)
        df_valide = df_sim[df_sim['Probabilite_Conforme'] >= 0.80]
        
        if df_valide.empty:
            st.error("Aucune recette sécurisée trouvée avec ces contraintes. L'IA refuse de prendre le risque.")
        else:
            # 5. Sélection de la recette la moins chère
            meilleure_recette = df_valide.loc[df_valide['Cout_Total'].idxmin()]
            
            # Affichage des résultats
            st.success("✅ Optimisation réussie ! L'IA a trouvé une recette moins chère et certifiée conforme.")
            
            cout_ia = meilleure_recette['Cout_Total']
            gain_mad = cout_baseline - cout_ia
            
            # Affichage des gains
            col_gain1, col_gain2 = st.columns(2)
            col_gain1.metric("Nouveau Coût Total", f"{cout_ia:,.2f} MAD", f"-{gain_mad:,.2f} MAD d'économies")
            col_gain2.metric("Confiance de l'IA (Conformité)", f"{meilleure_recette['Probabilite_Conforme']*100:.1f} %")
            
            # Affichage de la nouvelle recette
            st.write("**Nouvelle recommandation d'enfournement :**")
            col_r1, col_r2, col_r3, col_r4, col_r5 = st.columns(5)
            col_r1.metric("Ferraille Premium", f"{meilleure_recette['Qte_Premium_T']:.1f} T", f"{meilleure_recette['Qte_Premium_T']-35:.1f} T")
            col_r2.metric("Ferraille Standard", f"{meilleure_recette['Qte_Standard_T']:.1f} T", f"{meilleure_recette['Qte_Standard_T']-45:.1f} T")
            col_r3.metric("Ferraille Eco", f"{meilleure_recette['Qte_Eco_T']:.1f} T", f"{meilleure_recette['Qte_Eco_T']-30:.1f} T")
            col_r4.metric("Ferro-Manganèse", f"{meilleure_recette['Qte_FeMn_T']:.2f} T", f"{meilleure_recette['Qte_FeMn_T']-0.5:.2f} T")
            col_r5.metric("Coke", f"{meilleure_recette['Qte_Coke_T']:.2f} T", f"{meilleure_recette['Qte_Coke_T']-0.5:.2f} T")