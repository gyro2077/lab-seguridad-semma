import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from radon.raw import analyze
from radon.complexity import cc_visit


# ==========================
# Configuración general
# ==========================

# Umbral de probabilidad para marcar archivo como "riesgoso"
# Puedes sobreescribirlo con la variable de entorno VULN_THRESHOLD
DEFAULT_THRESHOLD = 0.4

# Directorios a excluir del análisis
EXCLUDE_DIRS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "__pycache__",
    "data",
    "models",
}


EXCLUDE_FILES = {
    "scanner.py",  # no analizar al propio escáner
}

def load_model():
    """
    Carga el modelo Random Forest entrenado en el notebook 02.
    Asumimos que el repositorio tiene la carpeta 'models/jm1_random_forest.pkl'
    en la raíz del proyecto.
    """
    base_dir = Path(__file__).resolve().parents[1]  # sube de src/ a raíz
    model_path = base_dir / "models" / "jm1_random_forest.pkl"

    if not model_path.exists():
        print(f"[ERROR] No se encontró el modelo en: {model_path}")
        sys.exit(1)

    model = joblib.load(model_path)
    return model, base_dir


def compute_metrics_for_file(file_path: Path):
    """
    Calcula las métricas:
      - loc: líneas de código (raw.loc de radon)
      - v_g: complejidad ciclomática aproximada (máxima por bloque)
      - branch_count: suma de (complexity - 1) por bloque (aprox. # de decisiones)

    Devuelve (loc, v_g, branch_count) o None si el archivo no se pudo analizar.
    """
    try:
        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
    except Exception as e:
        print(f"[WARN] No se pudo leer {file_path}: {e}")
        return None

    try:
        raw_metrics = analyze(code)
        loc = raw_metrics.loc

        blocks = cc_visit(code)
        if blocks:
            complexities = [b.complexity for b in blocks]
            v_g = max(complexities)
            # branchCount aproximado: complejidad - 1 por bloque
            branch_count = int(sum(max(0, c - 1) for c in complexities))
        else:
            # Archivo sin bloques analizables: asumimos algo mínimo
            v_g = 1
            branch_count = 0

        return loc, v_g, branch_count
    except Exception as e:
        print(f"[WARN] Error analizando complejidad en {file_path}: {e}")
        return None


def find_python_files(target_dir: Path):
    """
    Recorre recursivamente target_dir y devuelve una lista de paths .py
    excluyendo directorios y archivos no deseados.
    """
    py_files = []

    for root, dirs, files in os.walk(target_dir):
        # Filtrar directorios excluidos in-place
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        for name in files:
            if name.endswith(".py") and name not in EXCLUDE_FILES:
                py_files.append(Path(root) / name)

    return py_files


def main():
    # ==========================
    # 1. Cargar modelo y config
    # ==========================
    model, base_dir = load_model()

    # Directorio objetivo: por defecto la raíz del repo,
    # pero se puede sobreescribir con TARGET_DIR
    target_dir_env = os.getenv("TARGET_DIR", str(base_dir))
    target_dir = Path(target_dir_env).resolve()

    if not target_dir.exists():
        print(f"[ERROR] TARGET_DIR no existe: {target_dir}")
        sys.exit(1)

    # Umbral configurado por variable de entorno
    threshold_env = os.getenv("VULN_THRESHOLD")
    if threshold_env is not None:
        try:
            threshold = float(threshold_env)
        except ValueError:
            print(f"[WARN] VULN_THRESHOLD inválido '{threshold_env}', usando {DEFAULT_THRESHOLD}")
            threshold = DEFAULT_THRESHOLD
    else:
        threshold = DEFAULT_THRESHOLD

    print(f"[INFO] Usando modelo en: {base_dir / 'models' / 'jm1_random_forest.pkl'}")
    print(f"[INFO] Escaneando directorio: {target_dir}")
    print(f"[INFO] Umbral de probabilidad: {threshold}\n")

    # ==========================
    # 2. Encontrar archivos .py
    # ==========================
    py_files = find_python_files(target_dir)
    if not py_files:
        print("[INFO] No se encontraron archivos .py para analizar.")
        sys.exit(0)

    print(f"[INFO] Archivos Python encontrados: {len(py_files)}\n")

    # ================================
    # 3. Calcular métricas y predecir
    # ================================
    results = []

    for file_path in py_files:
        metrics = compute_metrics_for_file(file_path)
        if metrics is None:
            continue

        loc, v_g, branch_count = metrics

        # Vector de entrada en el mismo orden que entrenamos: [loc, v(g), branchCount]
        X = pd.DataFrame(
            [[loc, v_g, branch_count]],
            columns=["loc", "v(g)", "branchCount"]
        )
        proba = model.predict_proba(X)[0, 1]

        pred = int(proba >= threshold)

        results.append(
            {
                "file": str(file_path.relative_to(base_dir)),
                "loc": loc,
                "v_g": v_g,
                "branchCount": branch_count,
                "vulnerability_proba": round(proba, 4),
                "predicted_vulnerable": pred,
            }
        )

    if not results:
        print("[INFO] No se pudieron analizar archivos (todos fallaron).")
        sys.exit(0)

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values("vulnerability_proba", ascending=False)

    print("=== Resultados del escaneo ===")
    print(df_results.to_string(index=False))

    # ==========================
    # 4. Decisión de pipeline
    # ==========================
    risky = df_results[df_results["predicted_vulnerable"] == 1]

    if not risky.empty:
        print("\n[ALERTA] Se encontraron archivos con probabilidad de vulnerabilidad "
              f">= {threshold}.")
        # Opcional: aquí podrías filtrar por top N, crear issue, etc.
        sys.exit(1)
    else:
        print("\n[OK] Ningún archivo superó el umbral de probabilidad.")
        sys.exit(0)


if __name__ == "__main__":
    main()
