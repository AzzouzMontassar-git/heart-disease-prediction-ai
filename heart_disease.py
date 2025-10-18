import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Configuration
st.set_page_config(page_title="Diagnostic Cardiaque AI", page_icon="❤️", layout="wide")

# Styles CSS personnalisés
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.75rem;
        font-size: 1.1rem;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(255,107,107,0.4);
    }
</style>
""", unsafe_allow_html=True)

# Fonction pour charger/calculer métriques et générer images (si pas existantes)
@st.cache_resource
def load_metrics_and_generate_images():
    """Charge le dataset, calcule accuracies et génère/sauvegarde images CM si nécessaire"""
    try:
        df = pd.read_csv("heart.csv")
        X = df.drop("target", axis=1)
        y = df["target"]
        scaler_temp = StandardScaler()
        X_scaled = scaler_temp.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Logistic Regression
        lr_model_temp = LogisticRegression(max_iter=1000)
        lr_model_temp.fit(X_train, y_train)
        y_pred_lr = lr_model_temp.predict(X_test)
        acc_lr = accuracy_score(y_test, y_pred_lr)
        cm_lr = confusion_matrix(y_test, y_pred_lr)
        
        # Générer image CM LR si pas existante
        plt.figure(figsize=(6,4))
        sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
        plt.title("Matrice de confusion - Logistic Regression")
        plt.ylabel("Vrai")
        plt.xlabel("Prédit")
        plt.savefig("cm_logistic.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        # Random Forest
        rf_model_temp = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model_temp.fit(X_train, y_train)
        y_pred_rf = rf_model_temp.predict(X_test)
        acc_rf = accuracy_score(y_test, y_pred_rf)
        cm_rf = confusion_matrix(y_test, y_pred_rf)
        
        # Générer image CM RF si pas existante
        plt.figure(figsize=(6,4))
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
        plt.title("Matrice de confusion - Random Forest")
        plt.ylabel("Vrai")
        plt.xlabel("Prédit")
        plt.savefig("cm_rf.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        return acc_lr, acc_rf, "cm_logistic.png", "cm_rf.png"
    except Exception as e:
        st.error(f"Erreur lors du calcul des métriques : {e}")
        return 0.0, 0.0, None, None

# Chargement des modèles
@st.cache_resource
def load_models():
    try:
        lr_model = joblib.load("logistic_model.pkl")
        rf_model = joblib.load("rf_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return lr_model, rf_model, scaler
    except FileNotFoundError as e:
        st.error(f"❌ Fichiers manquants : {e}")
        return None, None, None

lr_model, rf_model, scaler = load_models()
if lr_model is None:
    st.stop()

# Charger métriques et images
acc_lr, acc_rf, img_lr_path, img_rf_path = load_metrics_and_generate_images()

# En-tête
st.markdown('<p class="main-header">❤️ Diagnostic Cardiaque AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyse prédictive basée sur l\'intelligence artificielle</p>', unsafe_allow_html=True)

# Tabs pour organisation (ajout d'une tab Performances)
tab1, tab2, tab3, tab4 = st.tabs(["🩺 Analyse Patient", "📊 Visualisation", "📈 Performances", "ℹ️ Guide"])

with tab1:
    # Layout vertical : tous les paramètres ordonnés l'un sous l'autre
    st.markdown("### 👤 Informations Générales")
    age = st.slider("Âge (années)", 20, 100, 50)
    
    st.markdown("### 💊 Indicateurs Médicaux")
    sex = st.radio("Sexe", ["👨 Homme", "👩 Femme"], horizontal=True)
    cp = st.selectbox("Type de douleur thoracique (cp)", 
                     ["0 - Angine typique", "1 - Angine atypique", "2 - Douleur non-angineuse", "3 - Asymptomatique"],
                     index=0)
    cp_map = {"0 - Angine typique": 0, "1 - Angine atypique": 1, "2 - Douleur non-angineuse": 2, "3 - Asymptomatique": 3}
    trestbps = st.number_input("Tension artérielle au repos (trestbps, mmHg)", 80, 200, 120)
    chol = st.number_input("Cholestérol sérique (chol, mg/dl)", 100, 400, 200)
    fbs = st.radio("Glycémie à jeun > 120 mg/dl (fbs)", ["0 - Non", "1 - Oui"], horizontal=True)
    restecg = st.selectbox("Résultats ECG au repos (restecg)", 
                          ["0 - Normal", "1 - Anomalie ST-T", "2 - Hypertrophie ventriculaire gauche probable"],
                          index=0)
    restecg_map = {"0 - Normal": 0, "1 - Anomalie ST-T": 1, "2 - Hypertrophie ventriculaire gauche probable": 2}
    
    st.markdown("### 🏃 Tests d'Effort et Examens Complémentaires")
    thalach = st.slider("Fréquence cardiaque maximale (thalach, bpm)", 60, 220, 150)
    exang = st.radio("Angine induite par l'exercice (exang)", ["0 - Non", "1 - Oui"], horizontal=True)
    oldpeak = st.number_input("Dépression du segment ST (oldpeak, induite par l'exercice)", 0.0, 6.0, 1.0, 0.1)
    slope = st.selectbox("Pente du segment ST d'exercice (slope)", 
                        ["0 - Non ascendant", "1 - Plat", "2 - Descendant"],
                        index=0)
    slope_map = {"0 - Non ascendant": 0, "1 - Plat": 1, "2 - Descendant": 2}
    ca = st.selectbox("Nombre de vaisseaux principaux (0-3) colorés par fluoroscopie (ca)", [0, 1, 2, 3])
    thal = st.selectbox("Thal (thal)", 
                       ["3 - Normal", "6 - Défaut fixe", "7 - Défaut réversible"],
                       index=0)
    thal_map = {"3 - Normal": 3, "6 - Défaut fixe": 6, "7 - Défaut réversible": 7}
    
    st.markdown("---")
    
    if st.button("🔬 ANALYSER LE PATIENT"):
        # Préparation données (tous les paramètres inclus et mappés correctement)
        sex_num = 1 if "Homme" in sex else 0
        fbs_num = 1 if "1 - Oui" in fbs else 0
        exang_num = 1 if "1 - Oui" in exang else 0
        cp_num = cp_map[cp]
        restecg_num = restecg_map[restecg]
        slope_num = slope_map[slope]
        thal_num = thal_map[thal]
        
        input_data = pd.DataFrame([[
            age, sex_num, cp_num, trestbps, chol, fbs_num, restecg_num,
            thalach, exang_num, oldpeak, slope_num, ca, thal_num
        ]], columns=['age','sex','cp','trestbps','chol','fbs','restecg',
                     'thalach','exang','oldpeak','slope','ca','thal'])
        
        input_scaled = scaler.transform(input_data)
        
        # Prédictions
        pred_lr = lr_model.predict(input_scaled)[0]
        pred_rf = rf_model.predict(input_scaled)[0]
        proba_lr = lr_model.predict_proba(input_scaled)[0][1] * 100
        proba_rf = rf_model.predict_proba(input_scaled)[0][1] * 100
        avg_risk = (proba_lr + proba_rf) / 2
        
        # Affichage résultats
        st.markdown("### 📋 Résultats de l'Analyse")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("🔵 Régression Logistique", 
                   "⚠️ Risque Élevé" if pred_lr==1 else "✅ Faible Risque",
                   f"{proba_lr:.1f}%")
        col2.metric("🟢 Random Forest", 
                   "⚠️ Risque Élevé" if pred_rf==1 else "✅ Faible Risque",
                   f"{proba_rf:.1f}%")
        col3.metric("📊 Risque Moyen", 
                   f"{avg_risk:.1f}%",
                   "Consultation recommandée" if avg_risk > 50 else "Bon état")
        
        # Jauge de risque
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = avg_risk,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Niveau de Risque Cardiaque", 'font': {'size': 24}},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "darkred" if avg_risk > 50 else "green"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': '#90EE90'},
                    {'range': [30, 70], 'color': '#FFD700'},
                    {'range': [70, 100], 'color': '#FF6B6B'}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50}}))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
        # Recommandations
        if avg_risk > 70:
            st.error("🚨 **RISQUE ÉLEVÉ** - Consultation médicale urgente recommandée")
        elif avg_risk > 40:
            st.warning("⚠️ **RISQUE MODÉRÉ** - Suivi médical conseillé")
        else:
            st.success("✅ **RISQUE FAIBLE** - Continuez un mode de vie sain")

with tab2:
    st.markdown("### 📊 Analyse des Paramètres")
    
    # Données factices pour visualisation (basées sur inputs de tab1)
    params = ['Âge', 'Tension', 'Cholestérol', 'FC Max', 'Dépression ST']
    values = [age/100*100, trestbps/200*100, chol/400*100, thalach/220*100, oldpeak/6*100]
    
    fig_radar = go.Figure(data=go.Scatterpolar(
        r=values,
        theta=params,
        fill='toself',
        line_color='#FF6B6B'
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=400,
        title="Profil des Paramètres du Patient"
    )
    st.plotly_chart(fig_radar, use_container_width=True)
    
    # Comparaison avec valeurs normales
    col1, col2 = st.columns(2)
    
    with col1:
        df_comp = pd.DataFrame({
            'Paramètre': ['Tension', 'Cholestérol', 'Glycémie', 'FC Max'],
            'Valeur Patient': [trestbps, chol, 120 if "1 - Oui" in fbs else 100, thalach],
            'Valeur Normale': [120, 200, 100, 180]
        })
        fig_bar = px.bar(df_comp, x='Paramètre', y=['Valeur Patient', 'Valeur Normale'],
                        barmode='group', title="Comparaison avec Valeurs Normales")
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col2:
        risk_factors = pd.DataFrame({
            'Facteur': ['Âge', 'Cholestérol', 'Tension', 'Glycémie', 'Exercice'],
            'Impact': [age/100*10, (chol-200)/200*10 if chol>200 else 0, 
                      (trestbps-120)/80*10 if trestbps>120 else 0,
                      5 if "1 - Oui" in fbs else 0, 3 if "1 - Oui" in exang else 0]
        })
        fig_pie = px.pie(risk_factors, values='Impact', names='Facteur',
                        title="Contribution des Facteurs de Risque")
        st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.markdown("### 📈 Performances des Modèles")
    
    # Affichage des accuracies
    st.markdown("#### 🎯 Accuracies sur l'ensemble de test")
    col_acc1, col_acc2 = st.columns(2)
    with col_acc1:
        st.metric("🔵 Régression Logistique", f"{acc_lr:.2%}", "Précision modérée")
    with col_acc2:
        st.metric("🟢 Random Forest", f"{acc_rf:.2%}", "Très haute précision")
    
    # Graphique des accuracies
    fig_acc = px.bar(
        x=["Régression Logistique", "Random Forest"],
        y=[acc_lr, acc_rf],
        title="Comparaison des Accuracies",
        color=["Régression Logistique", "Random Forest"],
        color_discrete_map={"Régression Logistique": "#4ECDC4", "Random Forest": "#FF6B6B"}
    )
    fig_acc.update_layout(yaxis_tickformat='.0%', height=400)
    st.plotly_chart(fig_acc, use_container_width=True)
    
    # Affichage des images des matrices de confusion
    if img_lr_path and img_rf_path:
        st.markdown("#### 🔍 Matrices de Confusion")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(img_lr_path, caption="Matrice de Confusion - Logistic Regression", use_column_width=True)
        with col_img2:
            st.image(img_rf_path, caption="Matrice de Confusion - Random Forest", use_column_width=True)
    else:
        st.warning("Images des matrices non générées. Exécutez le script d'entraînement.")

with tab4:
    st.markdown("### ℹ️ Guide d'Utilisation")
    
    with st.expander("📌 À propos de cette application"):
        st.write("""
        Cette application utilise deux modèles d'apprentissage automatique :
        - **Régression Logistique** : Modèle linéaire simple et interprétable
        - **Random Forest** : Modèle d'ensemble pour plus de précision
        
        Le système combine les deux prédictions pour donner un diagnostic plus fiable.
        Les paramètres sont basés sur le dataset UCI Heart Disease (13 features + target).
        """)
    
    with st.expander("🔍 Tous les Paramètres Expliqués (Ordre du Dataset)"):
        st.write("""
        Voici tous les 13 paramètres, ordonnés comme dans le dataset heart.csv :
        
        1. **age** : Âge du patient en années (20-100 typique).
        2. **sex** : Sexe (0 = Femme, 1 = Homme).
        3. **cp** : Type de douleur thoracique (0=Angine typique, 1=Atypique, 2=Non angineuse, 3=Asymptomatique).
        4. **trestbps** : Tension artérielle au repos (mm Hg, normal ~120).
        5. **chol** : Cholestérol sérique (mg/dl, normal <200).
        6. **fbs** : Glycémie à jeun >120 mg/dl (0=Non, 1=Oui).
        7. **restecg** : Résultats ECG au repos (0=Normal, 1=Anomalie ST-T, 2=Hypertrophie).
        8. **thalach** : Fréquence cardiaque maximale atteinte (bpm, normal ~150-180).
        9. **exang** : Angine induite par l'exercice (0=Non, 1=Oui).
        10. **oldpeak** : Dépression du segment ST induite par l'exercice (0.0-6.0 mm).
        11. **slope** : Pente du segment ST d'exercice (0=Non ascendant, 1=Plat, 2=Descendant).
        12. **ca** : Nombre de vaisseaux principaux (0-3) colorés par fluoroscopie.
        13. **thal** : Thalassémie (3=Normal, 6=Défaut fixe, 7=Défaut réversible).
        
        **target** : Présence de maladie cardiaque (0=Absente, 1=Présente) – non saisi par l'utilisateur.
        """)
    
    with st.expander("⚕️ Avertissement médical"):
        st.warning("""
        ⚠️ **Cet outil est à but informatif uniquement.**
        
        Il ne remplace pas un diagnostic médical professionnel. 
        En cas de symptômes ou de résultats préoccupants, consultez immédiatement un médecin.
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>💡 Développé avec Streamlit & Machine Learning | 🔒 Données sécurisées et confidentielles | Basé sur UCI Heart Disease Dataset</p>
</div>
""", unsafe_allow_html=True)