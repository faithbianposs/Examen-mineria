# 🎓 Student ML Dashboard — Streamlit App

Dashboard interactivo de Machine Learning para el análisis del dataset **Student Performance (UCI)**.

## 📁 Estructura del proyecto

```
student_app/
├── app.py              ← Aplicación principal Streamlit
├── student-por.csv     ← Dataset
├── requirements.txt    ← Dependencias
└── README.md           ← Este archivo
```

## 🚀 Instalación y ejecución

### 1. Requisitos previos
- Python 3.9+ instalado
- VS Code con extensión **Python** instalada

### 2. Crear entorno virtual (recomendado)
```bash
# En la terminal de VS Code (Ctrl + `)
python -m venv venv

# Activar en Windows:
venv\Scripts\activate

# Activar en Mac/Linux:
source venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Ejecutar la app
```bash
streamlit run app.py
```

La app se abrirá automáticamente en: **http://localhost:8501**

## 📊 Secciones del Dashboard

| Sección | Contenido |
|---------|-----------|
| 🏠 Inicio & Dataset | Vista del dataset, distribuciones, correlaciones |
| 🔀 Partición & Baseline | Split 70/15/15, data leakage, modelo base |
| 🔵 Segmentación | K-Means, Clustering Jerárquico, Silhouette |
| 🌳 Clasificación | Árbol de Decisión, Random Forest, métricas |
| 📊 Evaluación Comparativa | Curva ROC, tabla de resultados |
| 🔢 Matriz de Confusión | TN/FP/FN/TP con interpretación completa |

## ⚙️ Controles interactivos (sidebar)
- Umbral de aprobación (G3 ≥ N)
- K para clustering (2–8)
- Profundidad del árbol de decisión

## 🛠️ Tecnologías utilizadas
- **Streamlit** — Framework de web apps para Data Science
- **Plotly** — Gráficos interactivos
- **scikit-learn** — Modelos de ML
- **Pandas / NumPy** — Manipulación de datos
