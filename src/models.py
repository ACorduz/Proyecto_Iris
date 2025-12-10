from typing import Dict

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from .config import RANDOM_STATE


def build_models() -> Dict[str, Pipeline]:
    """
    Crea un diccionario con los modelos a entrenar.
    Usamos Pipeline para incluir estandarización donde tiene sentido.
    """
    models = {}

    # KNN con estandarización
    models["knn"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()), # KNN usa distancia entre puntos. Si una feature tiene valores muy grandes, puede influir más en la distancia que otras.
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]
    )

    # Regresión Logística con estandarización
    models["log_reg"] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                multi_class="auto",
                random_state=RANDOM_STATE,
            )),
        ]
    )

    # Árbol de decisión (no necesita escalado)
    models["tree"] = DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=None,
    )

    return models
