"""
Optimización multiobjetivo del perfil FAME mediante NSGA-II.

Objetivos (los indicados en OBJETIVOS):
  - maximizar Cetane Number
  - minimizar Iodine Value
  - minimizar CFPP

Configuración del algoritmo:
  - pop_size      = 300
  - n_gen         = 300
  - sampling      = GaussianSampling acotado con media/std empíricas
  - crossover     = SBX(prob=0.9, eta=15)
  - mutation      = PolynomialMutation(prob=1/n, eta=20)
  - repair        = BiodieselRepair (recorte a límites + renormalización a 100)
  - seed          = 1234
  - save_history  = True (necesario para la curva de hipervolumen)

Entradas:
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl
  MODELOS/modelos_genetico_filtro10.pkl

Salidas:
  RESULTADOS/pareto_filtro10.xlsx
      -> frente final (composiciones FAME) + propiedades predichas.
  RESULTADOS/historia_F.npy
      -> F de res.opt por generación, binario crudo (compatibilidad).
  RESULTADOS/hipervolumen_por_generacion.xlsx
      -> generación, HV, HV normalizado (HV/HV_final), nº de soluciones no
         dominadas en res.opt en esa generación.
  RESULTADOS/trayectoria_propiedades_por_generacion.xlsx
      -> por generación, estadísticos (min, mediana, max) de CN, IV y CFPP en
         los puntos no dominados, en escala real (CN positivo).
  RESULTADOS/genetico_meta.txt
      -> resumen de la ejecución para la memoria: HV inicial/final/factor,
         generación en la que se alcanza el 99 % del HV final, rangos finales
         de propiedades, ref_point usado, etc.
"""

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import os
import time
import numpy as np
import pandas as pd
import joblib

from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.hv import HV


# --- Configuración ---------------------------------------------------------

SEED = 1234
np.random.seed(SEED)

DATA_FILE    = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
MODELS_FILE  = "MODELOS/modelos_genetico_filtro10.pkl"

RESULTS_FILE = "RESULTADOS/pareto_filtro10.xlsx"
HISTORY_FILE = "RESULTADOS/historia_F.npy"
HV_FILE      = "RESULTADOS/hipervolumen_por_generacion.xlsx"
TRAYECT_FILE = "RESULTADOS/trayectoria_propiedades_por_generacion.xlsx"
META_FILE    = "RESULTADOS/genetico_meta.txt"

# Objetivos: (nombre_columna, 'max' | 'min')
OBJETIVOS = [
    ("Cetane Number",                  "max"),
    ("Indice Yodo [gI2/100g]",         "min"),
    ("Cold filter plugging point [C]", "min"),
]

POP_SIZE  = 300
N_GEN     = 300
P_CROSS   = 0.9
ETA_CROSS = 15
ETA_MUT   = 20

# Margen para el ref_point del hipervolumen: el nadir se empuja un 10 % del
# rango de cada objetivo hacia el lado "peor" (ver calcular_ref_point).
HV_REF_MARGIN = 1.1


# --- Operadores personalizados ---------------------------------------------

class GaussianSampling(Sampling):
    """Inicialización gaussiana acotada por FAME, con normalización a suma 100."""

    def __init__(self, means, stds, xl, xu):
        super().__init__()
        self.means = means
        self.stds  = stds
        self.xl    = xl
        self.xu    = xu

    def _do(self, problem, n_samples, **kwargs):
        n_var = problem.n_var
        X = np.random.normal(self.means, self.stds, (n_samples, n_var))
        X = np.clip(X, self.xl, self.xu)

        row_sum = X.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        X = X / row_sum * 100
        return X


class BiodieselRepair(Repair):
    """Recorta cada perfil a los límites empíricos y lo renormaliza a suma 100."""

    def __init__(self, xl, xu):
        super().__init__()
        self.xl = xl
        self.xu = xu

    def _do(self, problem, X, **kwargs):
        X = np.clip(X, self.xl, self.xu)
        row_sum = X.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        X = X / row_sum * 100
        return X


# --- Problema multiobjetivo ------------------------------------------------

class BiodieselProblem(Problem):

    def __init__(self, fame_cols, modelos, xl, xu):
        super().__init__(
            n_var    = len(fame_cols),
            n_obj    = len(OBJETIVOS),
            n_constr = 1,
            xl       = xl,
            xu       = xu,
        )
        self.fame_cols = fame_cols
        self.modelos   = modelos

    def _evaluate(self, X, out, *args, **kwargs):
        n = X.shape[0]
        F = np.zeros((n, len(OBJETIVOS)))
        G = np.zeros((n, 1))

        for i in range(n):
            fila    = X[i]
            fila_df = pd.DataFrame([fila], columns=self.fame_cols)

            # Predicción de cada propiedad objetivo
            pred = {prop: self.modelos[prop].predict(fila_df)[0]
                    for prop, _ in OBJETIVOS}

            # Los objetivos 'max' se niegan, porque pymoo siempre minimiza
            for j, (prop, modo) in enumerate(OBJETIVOS):
                F[i, j] = -pred[prop] if modo == "max" else pred[prop]

            # Restricción de suma en [90, 100]. El repair ya la cumple por
            # construcción, así que actúa solo como red de seguridad.
            total = fila.sum()
            G[i, 0] = max(0, 90 - total) + max(0, total - 100)

        out["F"] = F
        out["G"] = G


# --- Utilidades para HV y trayectorias -------------------------------------

def calcular_ref_point(F_history, margin=HV_REF_MARGIN):
    """Punto de referencia para el hipervolumen.

    Toma el nadir (peor valor de cada objetivo en el F interno, ya orientado a
    minimizar) y lo desplaza un (margin-1) del rango hacia el lado peor. Se usa
    un margen ADITIVO sobre el rango, no multiplicativo, para que sea correcto
    también con objetivos negados como el CN (cuyo F interno es negativo y, con
    un factor multiplicativo, se desplazaría en la dirección equivocada).

    F_history: lista de arrays de F por generación (cada uno (n_i, n_obj)).
    """
    all_F = np.vstack(F_history)
    worst = all_F.max(axis=0)
    best  = all_F.min(axis=0)
    span  = worst - best
    return worst + (margin - 1.0) * span


def desnegar(F, objetivos=OBJETIVOS):
    """Pasa F (interno, todo a minimizar) a valores reales deshaciendo la
    negación de los objetivos marcados como 'max'."""
    F_real = F.copy()
    for j, (_, modo) in enumerate(objetivos):
        if modo == "max":
            F_real[:, j] = -F_real[:, j]
    return F_real


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs("RESULTADOS", exist_ok=True)

    # 1) Carga de datos y modelos
    df = pd.read_pickle(DATA_FILE)
    fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
    modelos = joblib.load(MODELS_FILE)

    print(f"Dataset:  {DATA_FILE}, shape={df.shape}")
    print(f"FAMEs:    {len(fame_cols)}")
    print(f"Modelos:  {list(modelos.keys())}")
    print()

    # 2) Estadísticos empíricos por FAME (límites y sampling)
    stats = df[fame_cols].describe().T
    means = stats["mean"].values
    stds  = stats["std"].values
    xl    = stats["min"].values
    xu    = stats["max"].values

    # 3) Problema y algoritmo
    problem = BiodieselProblem(fame_cols, modelos, xl, xu)
    algorithm = NSGA2(
        pop_size  = POP_SIZE,
        sampling  = GaussianSampling(means, stds, xl, xu),
        crossover = SBX(prob=P_CROSS, eta=ETA_CROSS),
        mutation  = PM(prob=1 / len(fame_cols), eta=ETA_MUT),
        repair    = BiodieselRepair(xl, xu),
    )
    termination = get_termination("n_gen", N_GEN)

    # 4) Ejecución
    print(f"Lanzando NSGA-II: pop_size={POP_SIZE}, n_gen={N_GEN}")
    t0 = time.time()
    res = minimize(
        problem, algorithm, termination,
        seed=SEED, verbose=True, save_history=True,
    )
    tiempo_total = time.time() - t0
    print(f"\nTiempo total: {tiempo_total:.1f}s")

    # 5) Diagnóstico del frente
    nds = NonDominatedSorting().do(res.F, only_non_dominated_front=True)
    print(f"Soluciones en res.X:            {len(res.X)}")
    print(f"Soluciones NO dominadas reales: {len(nds)}")

    # 6) Guardado del frente final con sus propiedades predichas
    df_res = pd.DataFrame(res.X, columns=fame_cols)
    for prop in modelos:
        df_res[prop] = modelos[prop].predict(df_res[fame_cols])

    try:
        df_res.to_excel(RESULTS_FILE, index=False)
    except PermissionError:
        alt = RESULTS_FILE.replace(".xlsx", f"_{int(time.time())}.xlsx")
        df_res.to_excel(alt, index=False)
        print(f"Archivo bloqueado. Guardado en: {alt}")
    print(f"\nFrente guardado en: {RESULTS_FILE}")

    # 7) Historia de F por generación (binario crudo, compatibilidad)
    F_history = [gen.opt.get("F") for gen in res.history]
    F_history_arr = np.array(F_history, dtype=object)
    np.save(HISTORY_FILE, F_history_arr, allow_pickle=True)
    print(f"Historia F guardada en: {HISTORY_FILE}")

    # 8) Hipervolumen por generación
    print("\nCalculando hipervolumen por generación...")
    ref_point = calcular_ref_point(F_history)
    print(f"Punto de referencia HV: {ref_point}")
    hv_indicator = HV(ref_point=ref_point)

    hv_values = []
    n_nondom  = []
    for F_gen in F_history:
        hv_values.append(hv_indicator(F_gen))
        n_nondom.append(len(F_gen))
    hv_values = np.array(hv_values)
    n_nondom  = np.array(n_nondom)

    hv_inicial = hv_values[0]
    hv_final   = hv_values[-1]
    factor_crecimiento = hv_final / hv_inicial if hv_inicial > 0 else np.nan

    # Primera generación que alcanza el 99 % del HV final
    umbral_99 = 0.99 * hv_final
    gen_99 = int(np.argmax(hv_values >= umbral_99)) + 1  # 1-indexed

    df_hv = pd.DataFrame({
        "generacion":     np.arange(1, len(hv_values) + 1),
        "hipervolumen":   hv_values,
        "hv_normalizado": hv_values / hv_final,
        "n_no_dominadas": n_nondom,
    })
    df_hv.to_excel(HV_FILE, index=False)
    print(f"HV por generación guardado en: {HV_FILE}")
    print(f"  HV inicial: {hv_inicial:.2f}")
    print(f"  HV final:   {hv_final:.2f}")
    print(f"  Factor de crecimiento: x{factor_crecimiento:.2f}")
    print(f"  99 % del HV final alcanzado en generación: {gen_99}")

    # 9) Trayectoria de propiedades por generación
    print("\nCalculando trayectoria de propiedades por generación...")
    obj_short = ["CN", "IV", "CFPP"]

    filas_trayect = []
    for g, F_gen in enumerate(F_history, start=1):
        F_real = desnegar(F_gen)  # CN positivo; IV y CFPP sin cambio
        fila = {"generacion": g}
        for j, short in enumerate(obj_short):
            fila[f"{short}_min"]    = float(F_real[:, j].min())
            fila[f"{short}_median"] = float(np.median(F_real[:, j]))
            fila[f"{short}_max"]    = float(F_real[:, j].max())
        filas_trayect.append(fila)

    df_trayect = pd.DataFrame(filas_trayect)
    df_trayect.to_excel(TRAYECT_FILE, index=False)
    print(f"Trayectorias guardadas en: {TRAYECT_FILE}")

    # Rangos finales (última generación)
    F_final_real = desnegar(F_history[-1])
    rango_final = {
        "CN":   (F_final_real[:, 0].min(), F_final_real[:, 0].max()),
        "IV":   (F_final_real[:, 1].min(), F_final_real[:, 1].max()),
        "CFPP": (F_final_real[:, 2].min(), F_final_real[:, 2].max()),
    }

    # 10) Metadatos de la ejecución
    with open(META_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("NSGA-II - Resumen de la ejecución\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Semilla (seed): {SEED}\n")
        f.write(f"Población:      {POP_SIZE}\n")
        f.write(f"Generaciones:   {N_GEN}\n")
        f.write(f"SBX:            prob={P_CROSS}, eta={ETA_CROSS}\n")
        f.write(f"PM:             prob=1/{len(fame_cols)}, eta={ETA_MUT}\n\n")

        f.write(f"Tiempo total:   {tiempo_total:.1f} s\n\n")

        f.write(f"Soluciones en res.X:            {len(res.X)}\n")
        f.write(f"Soluciones NO dominadas reales: {len(nds)}\n\n")

        f.write("Hipervolumen:\n")
        f.write(f"  Ref point (nadir + {HV_REF_MARGIN - 1:.0%} del rango): "
                f"{ref_point.tolist()}\n")
        f.write(f"  HV inicial:            {hv_inicial:.4f}\n")
        f.write(f"  HV final:              {hv_final:.4f}\n")
        f.write(f"  Factor de crecimiento: x{factor_crecimiento:.2f}\n")
        f.write(f"  Gen. para 99 % HV:     {gen_99}\n\n")

        f.write("Rangos finales (frente):\n")
        for short, (mn, mx) in rango_final.items():
            f.write(f"  {short:<5s}: [{mn:.2f}, {mx:.2f}]\n")

    print(f"\nMetadatos guardados en: {META_FILE}")
    print("\nResultados completos en: RESULTADOS/")


if __name__ == "__main__":
    main()