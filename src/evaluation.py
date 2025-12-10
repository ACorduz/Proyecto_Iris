import os
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline

from .config import OUTPUT_DIR
from .data import IrisData
from .visualization import plot_confusion_matrix


def train_and_evaluate_models(
    iris_data: IrisData,
    models: Dict[str, Pipeline],
) -> pd.DataFrame:
    """
    Entrena los modelos, evalúa en el conjunto de prueba y guarda resultados.

    Devuelve un DataFrame con métricas (accuracy) de todos los modelos.
    """
    metrics_rows = []

    for name, model in models.items():
        print("=" * 80)
        print(f"Entrenando modelo: {name}")
        print("=" * 80)

        # Entrenamiento
        model.fit(iris_data.X_train, iris_data.y_train)

        # Predicción
        y_pred = model.predict(iris_data.X_test)

        # Accuracy
        acc = accuracy_score(iris_data.y_test, y_pred)
        print(f"Accuracy en test ({name}): {acc:.4f}")

        # Matriz de confusión
        cm = confusion_matrix(iris_data.y_test, y_pred)
        print("Matriz de confusión:")
        print(cm)

        # Reporte de clasificación
        report = classification_report(
            iris_data.y_test,
            y_pred,
            target_names=iris_data.target_names,
        )
        print("Reporte de clasificación:")
        print(report)

        # Guardar gráfico de matriz de confusión
        cm_filename = f"confusion_matrix_{name}.png"
        plot_confusion_matrix(
            cm,
            iris_data.target_names,
            title=f"Matriz de confusión - {name}",
            filename=cm_filename,
        )

        # Guardar reporte de clasificación en TXT
        report_filename = os.path.join(
            OUTPUT_DIR, f"classification_report_{name}.txt"
        )
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write(f"Modelo: {name}\n")
            f.write(f"Accuracy en test: {acc:.4f}\n\n")
            f.write("Reporte de clasificación\n")
            f.write(report)
        print(f"Reporte de clasificación guardado en: {report_filename}\n")

        metrics_rows.append(
            {
                "modelo": name,
                "accuracy_test": acc,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = os.path.join(OUTPUT_DIR, "metrics_summary.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Resumen de métricas guardado en: {metrics_path}")

    return metrics_df
