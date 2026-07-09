"""
Validación cruzada anidada de 6 modelos (Ridge, DecisionTree, RandomForest,
XGBoost, SVR-RBF, Dummy) sobre los targets indicados en TARGETS.

Esquema anidado:
  - Bucle externo: KFold(10). Estima el error de generalización.
  - Bucle interno: GridSearchCV(5). Elige los hiperparámetros usando SOLO el
    tramo de entrenamiento de cada fold externo, nunca el de test.

La estimación del error (MAE/MSE/R²) sale del procedimiento anidado, sin fuga
de información. Los hiperparámetros que se reportan en la tabla resumen son los
del modelo final, obtenidos reajustando la búsqueda sobre todo el dataset; eso
sirve para el modelo que luego se persiste, no para medir el error.

Entrada:
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl

Salidas:
  RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx
      -> resumen con MAE/MSE/R² por (target, modelo) y mejores hiperparámetros
         (formato compatible con train_ml_generar_modelos.py).
  RESULTADOS/cv_predicciones_out_of_fold.xlsx
      -> para cada (target, modelo, muestra): y_real, y_pred y fold. Permite
         reconstruir el scatter pred-vs-real del Cap 5.
  RESULTADOS/cv_metricas_por_fold.xlsx
      -> MAE/MSE/R² por fold de la KFold(10) externa. Permite reportar media y
         desviación entre folds.
  RESULTADOS/cv_gridsearch_resultados.xlsx
      -> cv_results_ del GridSearch final (sobre todo el dataset): todas las
         combinaciones probadas y su mean_test_score, para justificar la
         elección de modelo.
"""

import os
import time
import pandas as pd

from sklearn.model_selection import KFold, cross_val_predict, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor


# --- Configuración ---------------------------------------------------------

RANDOM_STATE = 1234
SCORING      = "neg_mean_squared_error"

DATA_FILE         = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
RESULTS_FILE      = "RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx"
PRED_FILE         = "RESULTADOS/cv_predicciones_out_of_fold.xlsx"
METRICS_FOLD_FILE = "RESULTADOS/cv_metricas_por_fold.xlsx"
GS_FILE           = "RESULTADOS/cv_gridsearch_resultados.xlsx"

# Propiedades a modelar. Cambiar esta lista para entrenar también PP, CP, etc.
TARGETS = [
    "Cetane Number",
    "Indice Yodo [gI2/100g]",
    "Cold filter plugging point [C]",
]


# --- Definición de modelos y rejillas --------------------------------------

def construir_modelos():
    return [
        ("Ridge", Ridge(), None),

        ("DecisionTree",
         DecisionTreeRegressor(random_state=RANDOM_STATE),
         {"max_depth": [2, 3, 5, 10, None]}),

        ("RandomForest",
         RandomForestRegressor(random_state=RANDOM_STATE),
         {"n_estimators": [50, 100, 200],
          "max_depth":    [3, 5, 10, None]}),

        ("XGBoost",
         XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
         {"n_estimators": [50, 100, 200],
          "max_depth":    [3, 5, 7]}),

        ("SVR_RBF",
         SVR(kernel="rbf"),
         {"C":     [0.1, 1, 10, 100],
          "gamma": ["scale", 0.001, 0.01, 0.1]}),

        ("Dummy", DummyRegressor(strategy="mean"), None),
    ]


# --- Experimento por (target, modelo) --------------------------------------

def launch_exp(X, y, name, model, params,
               resultados, predicciones, metricas_fold, gridsearches):

    inner_cv = KFold(n_splits=5,  shuffle=True, random_state=RANDOM_STATE)
    outer_cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    # Estimador del bucle externo. Si el modelo tiene rejilla, se envuelve en
    # un GridSearchCV: de este modo la búsqueda de hiperparámetros se repite
    # dentro de cada fold externo, sobre su propio entrenamiento. Esto es lo
    # que hace anidada la validación y evita la fuga de información.
    if params:
        estimator = GridSearchCV(model, params, cv=inner_cv,
                                 scoring=SCORING, n_jobs=-1)
    else:
        estimator = model

    t0 = time.time()

    # Predicciones out-of-fold del bucle externo. Cada muestra se predice con
    # un modelo cuyos hiperparámetros se eligieron sin haberla visto nunca.
    y_pred = cross_val_predict(estimator, X, y, cv=outer_cv)

    # Hiperparámetros del modelo final y rejilla completa: se obtienen
    # reajustando la búsqueda sobre todo el dataset. Es legítimo porque define
    # el modelo que se desplegará y alimenta la Tabla 5.1; el error ya está
    # estimado, sin sesgo, en y_pred.
    best_params = None
    best_score  = None
    if params:
        gs_full = GridSearchCV(model, params, cv=inner_cv,
                               scoring=SCORING, n_jobs=-1)
        gs_full.fit(X, y)
        best_params = gs_full.best_params_
        best_score  = gs_full.best_score_

        df_gs = pd.DataFrame(gs_full.cv_results_)
        df_gs.insert(0, "target", y.name)
        df_gs.insert(1, "modelo", name)
        gridsearches.append(df_gs)

    elapsed = time.time() - t0

    # Métricas globales sobre todas las predicciones out-of-fold
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    r2  = r2_score(y, y_pred)

    resultados.append({
        "target":          y.name,
        "modelo":          name,
        "MAE":             mae,
        "MSE":             mse,
        "R2":              r2,
        "tiempo_seg":      elapsed,
        "best_params":     str(best_params),
        "best_score_cv5":  best_score,
        "n_muestras":      len(y),
    })

    # Métricas y predicciones por fold. Reutilizo outer_cv (misma semilla), así
    # que sus splits coinciden con los que usó cross_val_predict; para cada
    # fold tomo sus índices de test y calculo las métricas sobre y_pred.
    y_values = y.values
    for fold_idx, (_, test_idx) in enumerate(outer_cv.split(X), start=1):
        y_real_fold = y_values[test_idx]
        y_pred_fold = y_pred[test_idx]

        metricas_fold.append({
            "target":  y.name,
            "modelo":  name,
            "fold":    fold_idx,
            "n_test":  len(test_idx),
            "MAE":     mean_absolute_error(y_real_fold, y_pred_fold),
            "MSE":     mean_squared_error(y_real_fold, y_pred_fold),
            "R2":      r2_score(y_real_fold, y_pred_fold),
        })

        # Una fila por muestra, con su predicción out-of-fold
        for idx_loc, idx_global in enumerate(test_idx):
            predicciones.append({
                "target":         y.name,
                "modelo":         name,
                "indice_muestra": int(y.index[idx_global]),
                "fold":           fold_idx,
                "y_real":         float(y_real_fold[idx_loc]),
                "y_pred":         float(y_pred_fold[idx_loc]),
                "error":          float(y_pred_fold[idx_loc] - y_real_fold[idx_loc]),
            })

    print(f"  {name:<14s}  MAE={mae:7.3f}  MSE={mse:8.3f}  R²={r2:6.3f}"
          f"  ({elapsed:5.1f}s)")
    if best_params:
        print(f"      best_params: {best_params}")


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs("RESULTADOS", exist_ok=True)

    df = pd.read_pickle(DATA_FILE)
    print(f"Dataset: {DATA_FILE}, shape={df.shape}\n")

    fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]

    resultados    = []
    predicciones  = []
    metricas_fold = []
    gridsearches  = []

    for target in TARGETS:
        print("=" * 70)
        print(f"Propiedad: {target}")
        print("=" * 70)

        df_t = df[df[target].notna()].copy()
        X = df_t[fame_cols]
        y = df_t[target]
        print(f"  N muestras válidas: {len(y)}\n")

        for name, model, params in construir_modelos():
            launch_exp(X, y, name, model, params,
                       resultados, predicciones, metricas_fold, gridsearches)
        print()

    # 1) Tabla resumen (compatible con el script de generación de modelos)
    pd.DataFrame(resultados).to_excel(RESULTS_FILE, index=False)
    print(f"Resultados resumen guardados en: {RESULTS_FILE}")

    # 2) Predicciones out-of-fold detalladas
    pd.DataFrame(predicciones).to_excel(PRED_FILE, index=False)
    print(f"Predicciones por muestra en: {PRED_FILE}")

    # 3) Métricas por fold
    df_metr = pd.DataFrame(metricas_fold)
    df_metr.to_excel(METRICS_FOLD_FILE, index=False)
    print(f"Métricas por fold en: {METRICS_FOLD_FILE}")

    # Resumen agregado por (target, modelo): media y desviación entre folds
    print("\nResumen entre folds (media ± std):")
    agg = (df_metr.groupby(["target", "modelo"])
                  .agg(MAE_mean=("MAE", "mean"),  MAE_std=("MAE", "std"),
                       MSE_mean=("MSE", "mean"),  MSE_std=("MSE", "std"),
                       R2_mean=("R2",  "mean"),   R2_std=("R2",  "std"))
                  .round(3))
    print(agg.to_string())

    # 4) Rejilla completa del GridSearch final
    if gridsearches:
        df_gs_all = pd.concat(gridsearches, ignore_index=True)
        cols_keep = ["target", "modelo", "params",
                     "mean_test_score", "std_test_score", "rank_test_score",
                     "mean_fit_time"]
        cols_keep = [c for c in cols_keep if c in df_gs_all.columns]
        df_gs_all[cols_keep].to_excel(GS_FILE, index=False)
        print(f"\nResultados de GridSearchCV en: {GS_FILE}")


if __name__ == "__main__":
    main()