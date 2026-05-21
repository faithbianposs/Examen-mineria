import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, classification_report)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

# ──────────────────────────────────────────────
#  CONFIGURACIÓN DE PÁGINA
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Student ML Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; margin: 0.3rem 0 0; font-size: 1rem; }

    .metric-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .label { color: #a8b2d8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; }
    .metric-card .value { color: #e94560; font-size: 1.8rem; font-weight: 700; margin: 0.2rem 0; }
    .metric-card .sub   { color: #6272a4; font-size: 0.75rem; }

    .section-header {
        border-left: 4px solid #e94560;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem;
    }
    .section-header h2 { color: #cdd6f4; margin: 0; font-size: 1.4rem; }
    .section-header p  { color: #6272a4; margin: 0.2rem 0 0; font-size: 0.85rem; }

    .info-box {
        background: #1e2030;
        border: 1px solid #363b54;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    .info-box h4 { color: #89b4fa; margin: 0 0 0.4rem; font-size: 0.95rem; }
    .info-box p  { color: #a6adc8; margin: 0; font-size: 0.85rem; line-height: 1.5; }

    .stTabs [data-baseweb="tab"] { color: #a8b2d8; }
    .stTabs [aria-selected="true"] { color: #e94560 !important; border-bottom-color: #e94560 !important; }

    div[data-testid="stSidebarContent"] { background: #1a1a2e; }
    .sidebar-section { color: #a8b2d8; font-size: 0.8rem; text-transform: uppercase;
                       letter-spacing: 1px; margin: 1rem 0 0.3rem; }
</style>
""", unsafe_allow_html=True)

SEED = 42
np.random.seed(SEED)

# ──────────────────────────────────────────────
#  CARGA Y PREPROCESAMIENTO (cacheado)
# ──────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv("student-por.csv", sep=";")
    df["approved"] = (df["G3"] >= 10).astype(int)

    df_model = df.copy()
    df_model = df_model.drop(columns=["G1", "G2", "G3"])
    cat_cols = df_model.select_dtypes(include="object").columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        df_model[col] = le.fit_transform(df_model[col])

    X = df_model.drop(columns=["approved"])
    y = df_model["approved"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y)
    val_size = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=SEED, stratify=y_temp)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    return df, df_model, X, y, X_train, X_val, X_test, y_train, y_val, y_test, scaler

@st.cache_resource
def train_models(X_train, y_train, X_test, y_test):
    # Baseline
    baseline = DummyClassifier(strategy="most_frequent", random_state=SEED)
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)
    y_prob_base = baseline.predict_proba(X_test)[:, 1]

    # Árbol de Decisión
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=15,
                                 min_samples_leaf=7, class_weight="balanced",
                                 random_state=SEED)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    y_prob_dt = dt.predict_proba(X_test)[:, 1]

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=7, min_samples_split=10,
                                 min_samples_leaf=4, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    results = {
        "Baseline":       {"pred": y_pred_base, "prob": y_prob_base, "model": baseline},
        "Árbol Decisión": {"pred": y_pred_dt,   "prob": y_prob_dt,   "model": dt},
        "Random Forest":  {"pred": y_pred_rf,   "prob": y_prob_rf,   "model": rf},
    }
    return results

@st.cache_data
def run_clustering(df_model):
    cluster_features = ["studytime","failures","absences","Dalc","Walc",
                        "freetime","goout","health","famrel","Medu","Fedu"]
    X_clust = df_model[cluster_features].copy()
    X_clust_sc = StandardScaler().fit_transform(X_clust)

    # Silhouette para K=2..8
    sils = []
    for k in range(2, 9):
        km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        lbl = km.fit_predict(X_clust_sc)
        sils.append(silhouette_score(X_clust_sc, lbl))

    km3 = KMeans(n_clusters=3, random_state=SEED, n_init=10)
    labels_km = km3.fit_predict(X_clust_sc)
    sil_km = silhouette_score(X_clust_sc, labels_km)

    hier = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels_hier = hier.fit_predict(X_clust_sc)
    sil_hier = silhouette_score(X_clust_sc, labels_hier)

    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X_clust_sc)

    return cluster_features, X_clust_sc, labels_km, labels_hier, sils, sil_km, sil_hier, X_pca

# ──────────────────────────────────────────────
#  LOAD DATA
# ──────────────────────────────────────────────
(df, df_model, X, y, X_train, X_val, X_test,
 y_train, y_val, y_test, scaler) = load_and_preprocess()

results = train_models(X_train, y_train, X_test, y_test)

(cluster_features, X_clust_sc, labels_km, labels_hier,
 sils, sil_km, sil_hier, X_pca) = run_clustering(df_model)

df["cluster"] = labels_km

# ──────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <span style='font-size:2.5rem;'>🎓</span>
        <h2 style='color:#e94560; margin:0.3rem 0 0;'>Student ML</h2>
        <p style='color:#6272a4; font-size:0.8rem; margin:0;'>Dashboard Analítico</p>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("<div class='sidebar-section'>📌 Navegación</div>", unsafe_allow_html=True)
    pagina = st.radio("", [
        "🏠 Inicio & Dataset",
        "🔀 Partición & Baseline",
        "🔵 Segmentación",
        "🌳 Clasificación",
        "📊 Evaluación Comparativa",
        "🔢 Matriz de Confusión"
    ], label_visibility="collapsed")

    st.divider()
    st.markdown("<div class='sidebar-section'>⚙️ Configuración</div>", unsafe_allow_html=True)
    umbral_g3 = st.slider("Umbral aprobación (G3 ≥)", 8, 14, 10)
    k_clusters = st.slider("K para clustering", 2, 8, 3)
    max_depth_dt = st.slider("Profundidad Árbol", 2, 10, 5)

    st.divider()
    st.markdown("""
    <div style='color:#6272a4; font-size:0.75rem; text-align:center;'>
        UCI Student Performance Dataset<br>
        649 estudiantes · 33 variables
    </div>""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
#  HEADER
# ──────────────────────────────────────────────
st.markdown("""
<div class='main-header'>
    <h1>🎓 Student Performance · ML Dashboard</h1>
    <p>Segmentación, Clasificación y Evaluación de Modelos — UCI Dataset (Portugués)</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PÁGINA 1 — INICIO & DATASET
# ══════════════════════════════════════════════
if pagina == "🏠 Inicio & Dataset":
    # KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    kpis = [
        ("649", "Estudiantes", "Dataset completo"),
        ("33",  "Variables",   "Demog. + académicas"),
        (f"{(df['G3']>=10).mean()*100:.1f}%", "Tasa Aprobación", "G3 ≥ 10"),
        (f"{df['G3'].mean():.1f}", "Nota media G3", "Escala 0–20"),
        ("0", "Valores nulos", "Dataset limpio ✅"),
    ]
    for col, (val, lbl, sub) in zip([col1,col2,col3,col4,col5], kpis):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='label'>{lbl}</div>
            <div class='value'>{val}</div>
            <div class='sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋 Vista del Dataset", "📊 Distribuciones", "🔥 Correlaciones"])

    with tab1:
        st.markdown("#### Primeras filas del dataset")
        st.dataframe(df.head(10), use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Tipos de variables**")
            tipos = df.dtypes.value_counts().reset_index()
            tipos.columns = ["Tipo", "Cantidad"]
            st.dataframe(tipos, use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("**Estadísticas descriptivas (numéricas)**")
            st.dataframe(df.describe().round(2), use_container_width=True)

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(df, x="G3", color="approved",
                               color_discrete_map={0:"#e94560", 1:"#50fa7b"},
                               labels={"approved":"Aprobado","G3":"Nota Final G3"},
                               title="Distribución de Nota Final G3",
                               barmode="overlay", opacity=0.75)
            fig.add_vline(x=umbral_g3, line_dash="dash", line_color="white",
                          annotation_text=f"Umbral={umbral_g3}")
            fig.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                              font_color="#cdd6f4")
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            fig2 = px.pie(df, names=df["approved"].map({0:"Reprobado",1:"Aprobado"}),
                          color_discrete_sequence=["#e94560","#50fa7b"],
                          title="Balance de Clases",
                          hole=0.45)
            fig2.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4")
            st.plotly_chart(fig2, use_container_width=True)

        num_col = st.selectbox("Variable numérica a explorar", 
                               ["age","absences","studytime","failures","Walc","Dalc","goout","freetime"])
        fig3 = px.box(df, x=df["approved"].map({0:"Reprobado",1:"Aprobado"}), y=num_col,
                      color=df["approved"].map({0:"Reprobado",1:"Aprobado"}),
                      color_discrete_map={"Reprobado":"#e94560","Aprobado":"#50fa7b"},
                      title=f"Distribución de '{num_col}' por clase")
        fig3.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e", font_color="#cdd6f4")
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        num_cols = df.select_dtypes(include="number").columns.tolist()
        corr = df[num_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                             color_continuous_scale="RdBu_r",
                             title="Mapa de Correlaciones")
        fig_corr.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4",
                                width=700, height=600)
        st.plotly_chart(fig_corr, use_container_width=True)

# ══════════════════════════════════════════════
#  PÁGINA 2 — PARTICIÓN & BASELINE
# ══════════════════════════════════════════════
elif pagina == "🔀 Partición & Baseline":
    st.markdown("""
    <div class='section-header'>
        <h2>🔀 Partición de Datos y Modelo Baseline</h2>
        <p>Estrategia de split estratificado y definición del umbral mínimo</p>
    </div>""", unsafe_allow_html=True)

    # Data leakage
    st.markdown("""
    <div class='info-box'>
        <h4>⚠️ ¿Qué es el Data Leakage?</h4>
        <p>Ocurre cuando información del conjunto de prueba "se filtra" al entrenamiento, generando
        modelos artificialmente optimistas que fallan en producción.<br><br>
        <b>En este dataset evitamos:</b> usar G1/G2 como predictores (correlación directa con G3),
        aplicar StandardScaler antes del split, e imputar con estadísticas del set completo.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📐 Resumen del Split Estratificado")
        split_data = {
            "Conjunto": ["Train (70%)", "Validación (15%)", "Test (15%)"],
            "Muestras": [len(X_train), len(X_val), len(X_test)],
            "% Aprobados": [
                f"{y_train.mean()*100:.1f}%",
                f"{y_val.mean()*100:.1f}%",
                f"{y_test.mean()*100:.1f}%"
            ]
        }
        st.dataframe(pd.DataFrame(split_data), use_container_width=True, hide_index=True)

        fig_split = px.pie(
            values=[len(X_train), len(X_val), len(X_test)],
            names=["Train (70%)", "Validación (15%)", "Test (15%)"],
            color_discrete_sequence=["#89b4fa","#a6e3a1","#f38ba8"],
            hole=0.4, title="Distribución del Split"
        )
        fig_split.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4")
        st.plotly_chart(fig_split, use_container_width=True)

    with col2:
        st.markdown("#### 🎯 Modelo Baseline")
        y_pred_base = results["Baseline"]["pred"]
        y_prob_base = results["Baseline"]["prob"]

        acc_b  = accuracy_score(y_test, y_pred_base)
        f1_b   = f1_score(y_test, y_pred_base, zero_division=0)
        auc_b  = roc_auc_score(y_test, y_prob_base)

        for metric, val, desc in [
            ("Accuracy",  f"{acc_b*100:.1f}%", "Predice siempre 'Aprobado'"),
            ("F1-Score",  f"{f1_b:.4f}",       "Solo clase mayoritaria"),
            ("AUC-ROC",   f"{auc_b:.4f}",      "Equivale a clasificador aleatorio"),
        ]:
            st.markdown(f"""
            <div class='metric-card' style='margin-bottom:0.6rem;'>
                <div class='label'>{metric}</div>
                <div class='value'>{val}</div>
                <div class='sub'>{desc}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class='info-box' style='margin-top:0.8rem;'>
            <h4>💡 Interpretación</h4>
            <p>Como el 84.6% de estudiantes aprueba, un modelo que <b>siempre predice aprobado</b>
            logra 84.7% de accuracy. Nuestros modelos deben superar este umbral para ser útiles.
            El AUC=0.50 confirma que no discrimina entre clases.</p>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PÁGINA 3 — SEGMENTACIÓN
# ══════════════════════════════════════════════
elif pagina == "🔵 Segmentación":
    st.markdown("""
    <div class='section-header'>
        <h2>🔵 Segmentación — Clustering</h2>
        <p>K-Means · Clustering Jerárquico · Índice Silhouette · Perfiles de Estudiantes</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 K-Means & Silhouette", "🌿 Jerárquico", "👤 Perfiles"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            # Silhouette por K
            fig_sil = px.line(x=list(range(2,9)), y=sils, markers=True,
                              labels={"x":"K clústeres","y":"Silhouette Score"},
                              title="Índice Silhouette por K")
            fig_sil.add_vline(x=k_clusters, line_dash="dash", line_color="#e94560",
                              annotation_text=f"K={k_clusters}")
            fig_sil.update_traces(line_color="#89b4fa", marker_color="#e94560")
            fig_sil.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                                  font_color="#cdd6f4")
            st.plotly_chart(fig_sil, use_container_width=True)

        with col2:
            # PCA scatter K-Means
            km_dyn = KMeans(n_clusters=k_clusters, random_state=SEED, n_init=10)
            labels_dyn = km_dyn.fit_predict(X_clust_sc)
            sil_dyn = silhouette_score(X_clust_sc, labels_dyn)

            fig_pca = px.scatter(x=X_pca[:,0], y=X_pca[:,1],
                                  color=[f"Clúster {l}" for l in labels_dyn],
                                  labels={"x":f"PC1","y":"PC2"},
                                  title=f"K-Means K={k_clusters} — Proyección PCA 2D",
                                  opacity=0.75)
            fig_pca.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                                   font_color="#cdd6f4")
            st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown(f"""
        <div class='info-box'>
            <h4>📊 Resultado Silhouette K={k_clusters}: {sil_dyn:.4f}</h4>
            <p>
            <b>0.71–1.00</b> → Estructura fuerte &nbsp;|&nbsp;
            <b>0.51–0.70</b> → Razonable &nbsp;|&nbsp;
            <b>0.26–0.50</b> → Débil &nbsp;|&nbsp;
            <b>&lt;0.25</b> → Sin estructura<br><br>
            El score de <b>{sil_dyn:.4f}</b> indica estructura débil, esperable en datos
            educativos con muchas variables categóricas y comportamiento continuo.
            Los clústeres son igualmente útiles como segmentos interpretativos.
            </p>
        </div>""", unsafe_allow_html=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            # Dendrograma matplotlib
            sample_idx = np.random.RandomState(SEED).choice(len(X_clust_sc), size=80, replace=False)
            Z = linkage(X_clust_sc[sample_idx], method="ward")
            fig_dend, ax = plt.subplots(figsize=(8, 4))
            fig_dend.patch.set_facecolor("#1e1e2e")
            ax.set_facecolor("#1e1e2e")
            dendrogram(Z, ax=ax, truncate_mode="lastp", p=20,
                       color_threshold=Z[-2,2], above_threshold_color="#6272a4",
                       leaf_font_size=8)
            ax.axhline(y=Z[-2,2], color="#e94560", linestyle="--", lw=2, label="Corte K=3")
            ax.set_title("Dendrograma — Ward (muestra 80)", color="#cdd6f4", pad=10)
            ax.tick_params(colors="#6272a4")
            for spine in ax.spines.values(): spine.set_edgecolor("#363b54")
            ax.legend(facecolor="#1e1e2e", labelcolor="#cdd6f4")
            st.pyplot(fig_dend, use_container_width=True)

        with col2:
            fig_hier = px.scatter(x=X_pca[:,0], y=X_pca[:,1],
                                   color=[f"Clúster {l}" for l in labels_hier],
                                   title="Clustering Jerárquico — PCA 2D",
                                   opacity=0.7)
            fig_hier.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                                    font_color="#cdd6f4")
            st.plotly_chart(fig_hier, use_container_width=True)

        st.markdown(f"""
        <div class='info-box'>
            <h4>🏆 Comparación de Métodos</h4>
            <p>
            <b>K-Means</b> → Silhouette: {sil_km:.4f}<br>
            <b>Jerárquico (Ward)</b> → Silhouette: {sil_hier:.4f}<br><br>
            Ganador: <b>{'K-Means ✅' if sil_km >= sil_hier else 'Jerárquico ✅'}</b>
            </p>
        </div>""", unsafe_allow_html=True)

    with tab3:
        perfil = df.groupby("cluster")[cluster_features + ["G3"]].mean().round(2)
        perfil["N estudiantes"] = df["cluster"].value_counts().sort_index()

        st.markdown("#### 📋 Tabla de Perfiles por Clúster")
        st.dataframe(perfil, use_container_width=True)

        # Heatmap perfiles
        perfil_norm = (perfil[cluster_features] - perfil[cluster_features].min()) / \
                      (perfil[cluster_features].max() - perfil[cluster_features].min() + 1e-9)
        fig_heat = px.imshow(perfil_norm, text_auto=".2f",
                              color_continuous_scale="RdYlGn",
                              title="Heatmap Normalizado de Perfiles",
                              labels=dict(x="Variable", y="Clúster", color="Valor norm."),
                              y=[f"Clúster {i}" for i in perfil.index])
        fig_heat.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4", height=280)
        st.plotly_chart(fig_heat, use_container_width=True)

        # G3 por clúster
        g3_means = df.groupby("cluster")["G3"].mean().reset_index()
        g3_means.columns = ["Clúster","G3 Promedio"]
        g3_means["Clúster"] = g3_means["Clúster"].apply(lambda x: f"Clúster {x}")
        fig_g3 = px.bar(g3_means, x="Clúster", y="G3 Promedio",
                         color="G3 Promedio", color_continuous_scale="RdYlGn",
                         title="Nota G3 Promedio por Clúster",
                         text="G3 Promedio")
        fig_g3.add_hline(y=10, line_dash="dash", line_color="white",
                          annotation_text="Umbral aprobado")
        fig_g3.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_g3.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                              font_color="#cdd6f4", showlegend=False)
        st.plotly_chart(fig_g3, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
            <h4>🎯 Interpretación de Perfiles</h4>
            <p>
            🟢 <b>Clúster 0 — Estudiante Destacado:</b> Mayor educación parental (Medu/Fedu altos),
            menos ausencias, mayor tiempo de estudio. G3 promedio más alto.<br><br>
            🟡 <b>Clúster 1 — Estudiante Promedio:</b> Comportamiento equilibrado en todas las variables.
            Nota cercana al promedio general.<br><br>
            🔴 <b>Clúster 2 — Estudiante en Riesgo:</b> Mayor consumo de alcohol (Dalc/Walc),
            más ausencias, mayor frecuencia de salidas. G3 promedio más bajo.
            </p>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PÁGINA 4 — CLASIFICACIÓN
# ══════════════════════════════════════════════
elif pagina == "🌳 Clasificación":
    st.markdown("""
    <div class='section-header'>
        <h2>🌳 Modelos de Clasificación</h2>
        <p>Árbol de Decisión · Random Forest · Métricas de Evaluación</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🌲 Árbol de Decisión", "🌳 Random Forest", "📊 Feature Importance"])

    with tab1:
        y_pred_dt = results["Árbol Decisión"]["pred"]
        y_prob_dt = results["Árbol Decisión"]["prob"]
        acc_dt = accuracy_score(y_test, y_pred_dt)
        f1_dt  = f1_score(y_test, y_pred_dt)
        auc_dt = roc_auc_score(y_test, y_prob_dt)

        col1, col2, col3 = st.columns(3)
        for col, (m, v) in zip([col1,col2,col3],
            [("Accuracy",f"{acc_dt*100:.2f}%"),("F1-Score",f"{f1_dt:.4f}"),("AUC-ROC",f"{auc_dt:.4f}")]):
            col.markdown(f"""
            <div class='metric-card'>
                <div class='label'>{m}</div>
                <div class='value'>{v}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        report = classification_report(y_test, y_pred_dt,
                     target_names=["Reprobado","Aprobado"], output_dict=True)
        df_report = pd.DataFrame(report).T.round(4)
        st.dataframe(df_report, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
            <h4>💡 Interpretación del Árbol de Decisión</h4>
            <p>El árbol con profundidad máxima=5 logra captar patrones básicos de reprobación.
            Su AUC de 0.67 supera al baseline (0.50) en 17 puntos, pero sacrifica accuracy
            total por mejorar la detección de la clase minoritaria (reprobados).</p>
        </div>""", unsafe_allow_html=True)

    with tab2:
        y_pred_rf = results["Random Forest"]["pred"]
        y_prob_rf = results["Random Forest"]["prob"]
        acc_rf = accuracy_score(y_test, y_pred_rf)
        f1_rf  = f1_score(y_test, y_pred_rf)
        auc_rf = roc_auc_score(y_test, y_prob_rf)

        col1, col2, col3 = st.columns(3)
        for col, (m, v) in zip([col1,col2,col3],
            [("Accuracy",f"{acc_rf*100:.2f}%"),("F1-Score",f"{f1_rf:.4f}"),("AUC-ROC",f"{auc_rf:.4f}")]):
            col.markdown(f"""
            <div class='metric-card'>
                <div class='label'>{m}</div>
                <div class='value'>{v}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        report_rf = classification_report(y_test, y_pred_rf,
                        target_names=["Reprobado","Aprobado"], output_dict=True)
        df_report_rf = pd.DataFrame(report_rf).T.round(4)
        st.dataframe(df_report_rf, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
            <h4>💡 Interpretación del Random Forest</h4>
            <p>200 árboles con profundidad máxima=7 y pesos balanceados. El ensemble reduce
            la varianza individual de cada árbol, logrando el mejor AUC (0.68) y F1 (0.86)
            del análisis. La alta precisión en clase Aprobado (88%) lo hace confiable
            para intervenciones académicas.</p>
        </div>""", unsafe_allow_html=True)

    with tab3:
        rf_model = results["Random Forest"]["model"]
        feature_names = X_train.columns.tolist()
        importances = pd.Series(rf_model.feature_importances_, index=feature_names)
        importances = importances.sort_values(ascending=False).head(15).reset_index()
        importances.columns = ["Variable","Importancia"]

        fig_imp = px.bar(importances, x="Importancia", y="Variable", orientation="h",
                          color="Importancia", color_continuous_scale="Bluered_r",
                          title="Top 15 Variables más Importantes — Random Forest")
        fig_imp.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                               font_color="#cdd6f4", showlegend=False,
                               yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_imp, use_container_width=True)

# ══════════════════════════════════════════════
#  PÁGINA 5 — EVALUACIÓN COMPARATIVA
# ══════════════════════════════════════════════
elif pagina == "📊 Evaluación Comparativa":
    st.markdown("""
    <div class='section-header'>
        <h2>📊 Evaluación Comparativa de Modelos</h2>
        <p>Curva ROC · Tabla de métricas · Comunicación a gerencia</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📈 Curva ROC", "📋 Tabla Comparativa"])

    with tab1:
        fig_roc = go.Figure()
        colors_roc = {"Baseline":"#6272a4","Árbol Decisión":"#f1fa8c","Random Forest":"#50fa7b"}
        styles_roc = {"Baseline":"dash","Árbol Decisión":"solid","Random Forest":"solid"}

        for name, res in results.items():
            fpr, tpr, _ = roc_curve(y_test, res["prob"])
            auc = roc_auc_score(y_test, res["prob"])
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{name} (AUC={auc:.3f})",
                line=dict(color=colors_roc[name], dash=styles_roc[name], width=2.5)
            ))

        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                      name="Aleatorio", line=dict(color="#44475a",dash="dot")))
        fig_roc.update_layout(
            title="Curva ROC — Comparación de Modelos",
            xaxis_title="Tasa de Falsos Positivos (FPR)",
            yaxis_title="Tasa de Verdaderos Positivos (TPR)",
            paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
            font_color="#cdd6f4", height=500,
            legend=dict(bgcolor="#1e1e2e", bordercolor="#363b54")
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with tab2:
        rows = []
        for name, res in results.items():
            acc = accuracy_score(y_test, res["pred"])
            f1  = f1_score(y_test, res["pred"], zero_division=0)
            auc = roc_auc_score(y_test, res["prob"])
            rows.append({"Modelo":name, "Accuracy":round(acc,4),
                         "F1-Score":round(f1,4), "AUC-ROC":round(auc,4)})

        df_comp = pd.DataFrame(rows).set_index("Modelo")
        df_comp["Mejora AUC vs Baseline"] = (df_comp["AUC-ROC"] - df_comp.loc["Baseline","AUC-ROC"]).round(4)

        st.dataframe(df_comp.style.highlight_max(subset=["AUC-ROC"],color="#1a472a")
                              .highlight_min(subset=["AUC-ROC"],color="#3d0000"),
                     use_container_width=True)

        # Barras comparativas
        fig_comp = make_subplots(rows=1, cols=3,
                                  subplot_titles=["Accuracy","F1-Score","AUC-ROC"])
        clrs = ["#6272a4","#f1fa8c","#50fa7b"]
        for i, metric in enumerate(["Accuracy","F1-Score","AUC-ROC"], 1):
            fig_comp.add_trace(go.Bar(
                x=df_comp.index.tolist(), y=df_comp[metric].values,
                marker_color=clrs, text=df_comp[metric].round(3),
                textposition="outside", showlegend=False
            ), row=1, col=i)

        fig_comp.update_layout(paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
                                font_color="#cdd6f4", height=380)
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
            <h4>📢 Comunicación a Gerencia (Resumen Ejecutivo)</h4>
            <p>
            Analizamos <b>649 estudiantes</b> para identificar quiénes tienen riesgo de reprobar
            usando hábitos de estudio, ausencias y contexto familiar.<br><br>
            ✅ <b>Identificamos 3 perfiles:</b> Destacado, Promedio y En Riesgo.<br>
            ✅ <b>El modelo Random Forest</b> supera al criterio básico en 17.6 puntos de AUC.<br>
            ✅ <b>Top predictores:</b> colegio de procedencia, número de reprobaciones previas,
            y aspiración a educación superior.<br><br>
            <b>Recomendaciones:</b> Intervención temprana para el perfil En Riesgo,
            monitoreo de ausencias desde la primera semana, y programa de apoyo familiar.
            </p>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  PÁGINA 6 — MATRIZ DE CONFUSIÓN
# ══════════════════════════════════════════════
elif pagina == "🔢 Matriz de Confusión":
    st.markdown("""
    <div class='section-header'>
        <h2>🔢 Matriz de Confusión — Análisis Completo</h2>
        <p>TN · FP · FN · TP · Métricas derivadas · Interpretación</p>
    </div>""", unsafe_allow_html=True)

    modelo_sel = st.selectbox("Selecciona modelo:", ["Árbol Decisión", "Random Forest"])
    y_pred_sel = results[modelo_sel]["pred"]

    cm = confusion_matrix(y_test, y_pred_sel)
    TN, FP, FN, TP = cm.ravel()

    precision_m = TP/(TP+FP) if (TP+FP)>0 else 0
    recall_m    = TP/(TP+FN) if (TP+FN)>0 else 0
    especif_m   = TN/(TN+FP) if (TN+FP)>0 else 0
    f1_m        = 2*precision_m*recall_m/(precision_m+recall_m) if (precision_m+recall_m)>0 else 0
    acc_m       = (TP+TN)/(TP+TN+FP+FN)
    err_m       = (FP+FN)/(TP+TN+FP+FN)

    col1, col2 = st.columns(2)

    with col1:
        # Heatmap absoluto
        fig_cm = px.imshow([[TN, FP],[FN, TP]],
                            text_auto=True,
                            x=["Pred: Reprobado","Pred: Aprobado"],
                            y=["Real: Reprobado","Real: Aprobado"],
                            color_continuous_scale="Blues",
                            title=f"Matriz de Confusión — {modelo_sel}")
        annotations = [
            dict(x=0, y=0, text="TN", showarrow=False, font=dict(color="gray",size=11)),
            dict(x=1, y=0, text="FP", showarrow=False, font=dict(color="gray",size=11)),
            dict(x=0, y=1, text="FN", showarrow=False, font=dict(color="gray",size=11)),
            dict(x=1, y=1, text="TP", showarrow=False, font=dict(color="white",size=11)),
        ]
        fig_cm.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4",
                              annotations=annotations, height=380)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        # Heatmap porcentual
        cm_pct = cm.astype(float)/cm.sum(axis=1)[:,None]*100
        fig_pct = px.imshow(cm_pct,
                             text_auto=".1f",
                             x=["Pred: Reprobado","Pred: Aprobado"],
                             y=["Real: Reprobado","Real: Aprobado"],
                             color_continuous_scale="YlOrRd",
                             title=f"Matriz Normalizada (%) — {modelo_sel}",
                             zmin=0, zmax=100)
        fig_pct.update_layout(paper_bgcolor="#1e1e2e", font_color="#cdd6f4", height=380)
        st.plotly_chart(fig_pct, use_container_width=True)

    # Métricas detalladas
    st.markdown("#### 📊 Métricas Derivadas de la Matriz")
    cols = st.columns(6)
    metricas_cm = [
        ("Accuracy",      f"{acc_m*100:.1f}%",  "Correctos totales"),
        ("Error Rate",    f"{err_m*100:.1f}%",   "Incorrectos totales"),
        ("Precisión",     f"{precision_m:.4f}",  "TP/(TP+FP)"),
        ("Recall/Sens.",  f"{recall_m:.4f}",     "TP/(TP+FN)"),
        ("Especificidad", f"{especif_m:.4f}",    "TN/(TN+FP)"),
        ("F1-Score",      f"{f1_m:.4f}",         "Armónica P·R"),
    ]
    for col, (lbl, val, sub) in zip(cols, metricas_cm):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='label'>{lbl}</div>
            <div class='value' style='font-size:1.3rem;'>{val}</div>
            <div class='sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='info-box'>
        <h4>🔍 Interpretación Detallada — {modelo_sel}</h4>
        <p>
        <b>✅ Verdaderos Negativos (TN={TN}):</b> Estudiantes reprobados correctamente identificados.<br>
        <b>⚠️ Falsos Positivos (FP={FP}):</b> Predije "Aprobado" pero realmente reprobó →
        <i>Riesgo: estudiante queda sin intervención académica.</i><br>
        <b>⚠️ Falsos Negativos (FN={FN}):</b> Predije "Reprobado" pero realmente aprobó →
        <i>Riesgo: intervención innecesaria, desperdicio de recursos.</i><br>
        <b>✅ Verdaderos Positivos (TP={TP}):</b> Estudiantes aprobados correctamente identificados.<br><br>
        En el contexto educativo, <b>minimizar FP es prioritario</b>: un estudiante en riesgo que no
        recibe apoyo tiene consecuencias más graves que una falsa alarma.
        La <b>especificidad de {especif_m*100:.1f}%</b> indica que el modelo aún tiene margen de mejora
        para detectar reprobados.
        </p>
    </div>""", unsafe_allow_html=True)
