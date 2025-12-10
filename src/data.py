from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from .config import RANDOM_STATE, OUTPUT_DIR


@dataclass
class IrisData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    target_names: np.ndarray


def load_and_split_iris(test_size: float = 0.3) -> IrisData:
    """
    Carga el dataset Iris y lo divide en conjuntos de entrenamiento y prueba.
    """
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names) # features
    y = pd.Series(iris.target, name="target") # labels

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE, # aleatoriedad de la partición siempre igual
        stratify=y, # Conserva la proporción de cada especie en train y test
    )

    return IrisData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=iris.feature_names,
        target_names=iris.target_names,
    )


def simple_feature_summary(iris_data: IrisData) -> None:
    """
    Imprime y guarda un resumen estadístico de las características.
    Esto sirve para la sección de descripción de datos del informe.
    """
    print("=" * 80)
    print("Resumen de características (train set)")
    print("=" * 80)

    desc = iris_data.X_train.describe()
    print(desc)

    desc_path = f"{OUTPUT_DIR}/feature_summary.csv"
    desc.to_csv(desc_path)
    print(f"Resumen estadístico de features guardado en: {desc_path}\n")
