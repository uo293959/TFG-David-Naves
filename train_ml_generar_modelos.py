"""
Tras la validación cruzada anidada de train_ml.py, este script:
  1. Carga la tabla de resultados.
  2. Selecciona el mejor modelo por target (menor MSE, excluyendo el Dummy).
  3. Reentrena ese modelo sobre la totalidad de su dataset.
  4. Persiste los modelos finales con joblib para las Fases 2 (NSGA-II) y 3
     (formulación de mezclas).

Entrada:
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl
  RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx

Salidas:
  MODELOS/modelos_genetico_filtro10.pkl
      -> diccionario {target: modelo_entrenado}.
  MODELOS/modelos_seleccionados_meta.txt
      -> resumen por target: modelo elegido, hiperparámetros, MSE/MAE/R² y
         número de muestras.
"""

import os
import ast
import joblib
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor


# --- Configuración ---------------------------------------------------------

RANDOM_STATE = 1234

DATA_FILE    = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
RESULTS_FILE = "RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx"
MODELS_FILE  = "MODELOS/modelos_genetico_filtro10.pkl"
META_FILE    = "MODELOS/modelos_seleccionados_meta.txt"

# La misma lista que en train_ml.py.
TARGETS = [
    "Cetane Number",
    "Indice Yodo [gI2/100g]",
    "Cold filter plugging point [C]",
]

# Nombre del modelo -> constructor. El SVR se fija con kernel RBF.
MODEL_MAP = {
    "Ridge":        Ridge,
    "DecisionTree": DecisionTreeRegressor,
    "RandomForest": RandomForestRegressor,
    "XGBoost":      XGBRegressor,
    "SVR_RBF":      lambda **p: SVR(kernel="rbf", **p),
    "Dummy":        DummyRegressor,
}


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs("MODELOS", exist_ok=True)

    df = pd.read_pickle(DATA_FILE)
    df_results = pd.read_excel(RESULTS_FILE)

    fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
    modelos_finales = {}
    meta_rows = []

    for target in TARGETS:
        print("=" * 70)
        print(f"Propiedad: {target}")
        print("=" * 70)

        # Mejor modelo de la propiedad por menor MSE. Excluyo el Dummy para no
        # arriesgarme a persistir la línea base si algo fuera mal.
        df_prop  = df_results[(df_results["target"] == target) &
                              (df_results["modelo"] != "Dummy")]
        best_row = df_prop.loc[df_prop["MSE"].idxmin()]
        model_name = best_row["modelo"]

        # Los hiperparámetros se guardaron como texto en el xlsx; los recupero.
        # Si la celda es "None" (modelos sin rejilla), uso un dict vacío.
        params_str = best_row["best_params"]
        params = ast.literal_eval(params_str) if pd.notna(params_str) else {}
        if params is None:
            params = {}

        # random_state donde aplica, para que el reentrenamiento sea reproducible.
        if model_name in {"DecisionTree", "RandomForest", "XGBoost"}:
            params = {**params, "random_state": RANDOM_STATE}
        if model_name == "XGBoost":
            params = {**params, "verbosity": 0}

        model = MODEL_MAP[model_name](**params)

        df_model = df[df[target].notna()].copy()
        X = df_model[fame_cols]
        y = df_model[target]

        print(f"  Mejor modelo (menor MSE): {model_name}")
        print(f"  Hiperparámetros:          {params}")
        print(f"  MSE / MAE / R²:           "
              f"{best_row['MSE']:.3f} / {best_row['MAE']:.3f} / {best_row['R2']:.3f}")
        print(f"  Datos para reentrenamiento: {X.shape}")

        model.fit(X, y)
        modelos_finales[target] = model
        print(f"  Reentrenamiento completado.\n")

        meta_rows.append({
            "target":          target,
            "modelo_elegido":  model_name,
            "hiperparametros": params,
            "MSE_cv":          float(best_row["MSE"]),
            "MAE_cv":          float(best_row["MAE"]),
            "R2_cv":           float(best_row["R2"]),
            "n_muestras":      int(best_row["n_muestras"]),
        })

    joblib.dump(modelos_finales, MODELS_FILE)
    print(f"Modelos guardados en: {MODELS_FILE}")

    # Fichero de metadatos legible
    with open(META_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("Selección de modelos finales (menor MSE en CV anidada)\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Semilla (random_state): {RANDOM_STATE}\n\n")
        for row in meta_rows:
            f.write(f"Propiedad:        {row['target']}\n")
            f.write(f"Modelo elegido:   {row['modelo_elegido']}\n")
            f.write(f"Hiperparámetros:  {row['hiperparametros']}\n")
            f.write(f"MSE / MAE / R²:   {row['MSE_cv']:.3f} / "
                    f"{row['MAE_cv']:.3f} / {row['R2_cv']:.3f}\n")
            f.write(f"N. muestras:      {row['n_muestras']}\n")
            f.write("-" * 70 + "\n")
    print(f"Metadatos guardados en: {META_FILE}")


if __name__ == "__main__":
    main()