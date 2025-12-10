"""
Proyecto: Clasificación de flores Iris con ML supervisado.

Este main.py orquesta todo:
- Carga y partición de datos
- Resumen de características
- Gráficos de histogramas
- Construcción de modelos
- Entrenamiento y evaluación
"""

from src.data import load_and_split_iris, simple_feature_summary
from src.models import build_models
from src.visualization import plot_feature_histograms
from src.evaluation import train_and_evaluate_models


def main():
    # 1. Cargar y dividir datos
    iris_data = load_and_split_iris(test_size=0.3)

    # 2. Resumen de características + gráficos para el informe
    simple_feature_summary(iris_data)
    plot_feature_histograms(iris_data)

    # 3. Construir modelos
    models = build_models()

    # 4. Entrenar y evaluar
    metrics_df = train_and_evaluate_models(iris_data, models)

    # 5. Resumen final en consola
    print("=" * 80)
    print("RESUMEN FINAL DE MÉTRICAS (ACCURACY)")
    print("=" * 80)
    print(metrics_df)
    print("\nProyecto completado. Revisa la carpeta 'outputs' para ver:")
    print("- metrics_summary.csv")
    print("- confusion_matrix_<modelo>.png")
    print("- classification_report_<modelo>.txt")
    print("- feature_histograms.png")
    print("- feature_summary.csv")


if __name__ == "__main__":
    main()
