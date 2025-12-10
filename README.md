# 🌸 Clasificación de Flores Iris con Machine Learning

Proyecto de Machine Learning supervisado para la clasificación de flores Iris utilizando múltiples algoritmos de clasificación.

## 📋 Descripción

Este proyecto implementa y compara tres algoritmos de clasificación diferentes para predecir especies de flores Iris basándose en sus características físicas (longitud y ancho de sépalos y pétalos):

- **K-Nearest Neighbors (KNN)**
- **Regresión Logística**
- **Árbol de Decisión**

El proyecto incluye análisis exploratorio de datos, entrenamiento de modelos, evaluación de rendimiento y visualizaciones detalladas.

## 📊 Resultados

| Modelo | Accuracy |
|--------|----------|
| KNN | 91.11% |
| Regresión Logística | 91.11% |
| Árbol de Decisión | 93.33% |

## 🏗️ Estructura del Proyecto

```
ProyectoFinal/
├── main.py                 # Punto de entrada principal
├── requirements.txt        # Dependencias del proyecto
├── README.md              # Documentación del proyecto
├── src/                   # Código fuente
│   ├── __init__.py
│   ├── config.py         # Configuración global
│   ├── data.py           # Carga y procesamiento de datos
│   ├── models.py         # Definición de modelos
│   ├── evaluation.py     # Entrenamiento y evaluación
│   └── visualization.py  # Generación de gráficos
└── outputs/              # Resultados generados
    ├── metrics_summary.csv
    ├── feature_summary.csv
    ├── feature_histograms.png
    ├── confusion_matrix_knn.png
    ├── confusion_matrix_log_reg.png
    ├── confusion_matrix_tree.png
    ├── classification_report_knn.txt
    ├── classification_report_log_reg.txt
    └── classification_report_tree.txt
```

## 🚀 Instalación

### Requisitos Previos

- Python 3.7 o superior
- pip

### Pasos de Instalación

1. Clona o descarga este repositorio:
```bash
git clone <url-del-repositorio>
cd ProyectoFinal
```

2. Instala las dependencias:
```bash
pip install -r requirements.txt
```

## 💻 Uso

Para ejecutar el proyecto completo:

```bash
python main.py
```

Este comando:
1. Carga el dataset Iris y lo divide en conjuntos de entrenamiento (70%) y prueba (30%)
2. Genera un resumen estadístico de las características
3. Crea histogramas de las características
4. Entrena los tres modelos de clasificación
5. Evalúa cada modelo y genera métricas de rendimiento
6. Guarda todos los resultados en la carpeta `outputs/`

## 📈 Outputs Generados

El proyecto genera automáticamente los siguientes archivos en la carpeta `outputs/`:

### Métricas y Reportes
- `metrics_summary.csv`: Resumen de accuracy de todos los modelos
- `feature_summary.csv`: Estadísticas descriptivas de las características
- `classification_report_*.txt`: Reportes detallados de clasificación (precision, recall, f1-score)

### Visualizaciones
- `feature_histograms.png`: Distribución de las características del dataset
- `confusion_matrix_knn.png`: Matriz de confusión del modelo KNN
- `confusion_matrix_log_reg.png`: Matriz de confusión de Regresión Logística
- `confusion_matrix_tree.png`: Matriz de confusión del Árbol de Decisión

## 🛠️ Tecnologías Utilizadas

- **Python**: Lenguaje de programación principal
- **pandas**: Manipulación y análisis de datos
- **scikit-learn**: Implementación de algoritmos de ML y métricas
- **matplotlib**: Generación de visualizaciones

## 📝 Dataset

El proyecto utiliza el famoso dataset **Iris**, que contiene:
- 150 muestras de flores Iris
- 4 características: longitud y ancho de sépalo y pétalo
- 3 especies: Setosa, Versicolor y Virginica

## 🔍 Modelos Implementados

### K-Nearest Neighbors (KNN)
- Clasificador basado en los k vecinos más cercanos
- Configuración: k=5 vecinos

### Regresión Logística
- Modelo lineal para clasificación multiclase
- Iteraciones máximas: 200

### Árbol de Decisión
- Modelo basado en reglas de decisión jerárquicas
- Máxima profundidad: 5 niveles
