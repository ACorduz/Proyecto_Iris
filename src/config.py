import os

# Semilla para reproducibilidad
RANDOM_STATE = 42

# Carpeta donde se guardarán gráficos y tablas
OUTPUT_DIR = "outputs"

# Asegurarnos de que exista la carpeta de salida
os.makedirs(OUTPUT_DIR, exist_ok=True)
