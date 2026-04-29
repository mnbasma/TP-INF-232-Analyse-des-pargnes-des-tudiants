import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. CONFIGURATION
st.set_page_config(
    page_title="Investment Analytics | INF 232",
    page_icon="✨",
    layout="wide"
)

# 2. TITRE & PRÉSENTATION
st.title("📊 Student Investment Analyzer")
st.markdown("<p style='color: #636e72; font-size: 1.1em;'>Outil d'analyse de comportement financier et de modélisation prédictive.</p>", unsafe_allow_html=True)

with st.expander("📝 Note de méthodologie & Utilité du projet", expanded=True):
    st.write("""
    Cette application a été conçue pour analyser la structure financière d'un échantillon étudiant. 
    Elle permet de transformer des données brutes en informations stratégiques grâce à :
    * **L'Analyse Descriptive** : Pour comprendre la répartition globale des ressources.
    * **La Régression Linéaire** : Pour modéliser et prédire la capacité d'investissement.
    * **La Classification** : Pour segmenter les profils selon leur discipline financière.
    """)

# 3. COLLECTE DES DONNÉES (SIDEBAR)
with st.sidebar:
    st.header("📥 Saisie des Données")
    with st.form("data_form"):
        revenu = st.number_input("Revenu mensuel (CFA)", min_value=0, step=5000)
        epargne = st.number_input("Épargne/Investissement (CFA)", min_value=0, step=1000)
        age = st.slider("Âge", 17, 35, 20)
        risque = st.select_slider("Appétence au risque", options=["Faible", "Modérée", "Élevée"])
        submitted = st.form_submit_button("Enregistrer la donnée")

# LOGIQUE DE STOCKAGE
try:
    df = pd.read_csv("data_finance.csv")
except:
    df = pd.DataFrame(columns=["Revenu", "Epargne", "Age", "Risque"])

if submitted:
    new_data = pd.DataFrame([[revenu, epargne, age, risque]], columns=df.columns)
    df = pd.concat([df, new_data], ignore_index=True)
    df.to_csv("data_finance.csv", index=False)
    st.toast("Donnée synchronisée !", icon="✅")

# 4. DASHBOARD D'ANALYSE
if not df.empty:
    # Calcul des profils
    df['Profil'] = np.where(df['Epargne'] > df['Revenu']*0.2, "High Potential", "Standard Saver")

    # KPI - Indicateurs Clés (Consigne : Moyenne et Variance)
    st.markdown("#### 💡 Indicateurs de l'Échantillon")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Moyenne Revenu", f"{df['Revenu'].mean():,.0f} CFA")
    m2.metric("Moyenne Épargne", f"{df['Epargne'].mean():,.0f} CFA")
    m3.metric("Variance (Invest.)", f"{df['Epargne'].var():,.0f}")
    m4.metric("Taille Échantillon", f"{len(df)}")

    st.divider()

    # TABS (ONGLETS)
    tab1, tab2, tab3 = st.tabs(["✨ Statistiques & Distribution", "📈 Modèle Prédictif", "🔍 Segmentation"])

    with tab1:
        col_list, col_hist = st.columns([1, 1.2])
        with col_list:
            st.markdown("**Résumé Mathématique**")
            st.dataframe(df.describe().T, use_container_width=True)
        with col_hist:
            st.markdown("**Distribution des Revenus**")
            fig_hist, ax_hist = plt.subplots(figsize=(8, 5))
            sns.histplot(df['Revenu'], kde=True, color="orchid", ax=ax_hist)
            st.pyplot(fig_hist)
            st.caption("L'histogramme montre comment les revenus se répartissent. La courbe (KDE) indique la tendance de la distribution.")

    with tab2:
        st.markdown("#### 📉 Régression Linéaire & Corrélation")
        if len(df) > 1:
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.regplot(data=df, x="Revenu", y="Epargne", ax=ax, color="orchid", scatter_kws={'alpha':0.6})
            st.pyplot(fig)

            # EXPLICATION DE LA CORRÉLATION (Crucial pour la consigne)
            r = df['Revenu'].corr(df['Epargne'])
            st.info(f"**Coefficient de corrélation de Pearson (r) : {r:.2f}**")
            
            with st.expander("🧐 Comprendre ce résultat"):
                st.write(f"""
                Le coefficient de corrélation mesure la force du lien entre le Revenu et l'Épargne :
                * **Si r est proche de 1** : Il existe une relation linéaire forte. Plus le revenu augmente, plus l'épargne augmente de façon prévisible.
                * **Si r est proche de 0** : Il n'y a pas de lien direct. L'épargne ne dépend pas du revenu dans cet échantillon.
                * **Actuellement ({r:.2f})** : Cela indique la fiabilité de notre modèle pour prédire le futur.
                """)

            # SIMULATEUR DE PRÉDICTION
            st.markdown("---")
            st.markdown("#### 🤖 Simulateur : Prédire l'avenir")
            sim_rev = st.number_input("Entrez un revenu théorique pour tester le modèle :", value=100000)
            X = df[['Revenu']]
            y = df['Epargne']
            model = LinearRegression().fit(X, y)
            pred = model.predict([[sim_rev]])[0]
            st.success(f"D'après l'analyse des données, pour un revenu de **{sim_rev:,.0f} CFA**, l'investissement estimé serait de **{max(0, pred):,.0f} CFA**.")
        else:
            st.warning("Ajoutez au moins 2 entrées pour activer la modélisation.")

    with tab3:
        st.markdown("#### 🔍 Segmentation & Part des Profils")
        col_pie, col_table = st.columns([1, 1])
        
        with col_pie:
            st.markdown("**Répartition des Profils**")
            fig_pie, ax_pie = plt.subplots()
            profil_counts = df['Profil'].value_counts()
            ax_pie.pie(profil_counts, labels=profil_counts.index, autopct='%1.1f%%', startangle=140, colors=['#DA70D6', '#6c5ce7'])
            ax_pie.axis('equal')
            st.pyplot(fig_pie)
            
        with col_table:
            st.markdown("**Détails de la Classification**")
            st.write("Le système segmente les utilisateurs selon leur taux d'effort :")
            st.write("- **High Potential** : Investit plus de 20% de ses revenus.")
            st.write("- **Standard Saver** : Investit moins de 20% de ses revenus.")
            st.dataframe(df[['Revenu', 'Epargne', 'Profil']].tail(), use_container_width=True)

else:
    st.info("👋 Bienvenue ! Veuillez saisir des données dans le panneau latéral pour générer l'analyse.")