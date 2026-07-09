"""
Formulación de mezclas en tres modalidades, en línea con la práctica
industrial de trabajar con mezclas de pocos componentes:

  - libre:    BVLS sobre los N=50 candidatos más cercanos al objetivo, sin
              restringir el número de componentes activos.
  - ternaria: mejor mezcla de 3 componentes entre los N=50 candidatos.
              Búsqueda exhaustiva sobre las C(50,3) = 19.600 combinaciones.
  - binaria:  mejor mezcla de 2 componentes. C(50,2) = 1.225 combinaciones.

Como referencia se incluye además el match directo: el biodiésel real más
cercano al objetivo, sin mezclar. Sirve de línea base para cuantificar la
mejora de cada variante.

La mejor combinación de cada variante restringida se elige minimizando el
error ||A·w - x_target||₂ entre todas las combinaciones de k columnas. Para
cada combinación se resuelve BVLS y se renormalizan los pesos a suma 1; el
error se mide siempre sobre la composición ya renormalizada.

Entradas:
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl
  RESULTADOS/pareto_filtro10.xlsx
  MODELOS/modelos_genetico_filtro10.pkl

Salidas:
  RESULTADOS/mezclas_variante_libre.xlsx     -> detalle por solución (libre).
  RESULTADOS/mezclas_variante_ternaria.xlsx  -> detalle por solución (3 comp.).
  RESULTADOS/mezclas_variante_binaria.xlsx   -> detalle por solución (2 comp.).
  RESULTADOS/mezclas_resumen_comparativo.xlsx
      -> una fila por solución: error y nº de componentes de cada variante,
         error del match directo y sobrecostes, para el análisis del Cap 5.
  RESULTADOS/mezclas_meta.txt
      -> estadísticos globales por variante (error medio, mediana, p95, etc.)
         y porcentaje de soluciones que mejoran al match directo.

NOTA: para 300 soluciones, la ejecución completa puede tardar entre 15 y 30
minutos; la variante ternaria es la más costosa. Se imprime el progreso cada
10 soluciones con una estimación del tiempo restante.
"""

import os
import time
import itertools
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import lsq_linear


# --- Configuración ---------------------------------------------------------

DATA_FILE   = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
GEN_FILE    = "RESULTADOS/pareto_filtro10.xlsx"
MODELS_FILE = "MODELOS/modelos_genetico_filtro10.pkl"

OUT_DIR      = "RESULTADOS"
LIBRE_FILE   = os.path.join(OUT_DIR, "mezclas_variante_libre.xlsx")
TER_FILE     = os.path.join(OUT_DIR, "mezclas_variante_ternaria.xlsx")
BIN_FILE     = os.path.join(OUT_DIR, "mezclas_variante_binaria.xlsx")
RESUMEN_FILE = os.path.join(OUT_DIR, "mezclas_resumen_comparativo.xlsx")
META_FILE    = os.path.join(OUT_DIR, "mezclas_meta.txt")

N_CANDIDATOS = 50      # preselección por distancia euclídea
UMBRAL_PESO  = 0.01    # peso mínimo para considerar un componente "activo"


# --- Funciones de mezcla ---------------------------------------------------

def mezcla_bvls(X_sub, x_target):
    """Resuelve min ||X_sub.T @ w - x_target|| con w >= 0 (BVLS) y normaliza
    los pesos a suma 1. El error se calcula sobre la mezcla ya renormalizada.

    X_sub: (n_componentes, 20). x_target: (20,).
    Devuelve (w, mezcla, error).
    """
    res = lsq_linear(X_sub.T, x_target, bounds=(0, np.inf), method="bvls")
    w = res.x
    suma = w.sum()
    if suma > 0:
        w = w / suma
    mezcla = X_sub.T @ w
    error  = float(np.linalg.norm(mezcla - x_target))
    return w, mezcla, error


def mejor_combinacion_k(X_cand, idx_global, x_target, k):
    """Búsqueda exhaustiva entre todas las combinaciones de k columnas de
    X_cand. Devuelve (idx_seleccionados, pesos, mezcla, error) de la
    combinación con menor error.

    X_cand:     (n_cand, 20) — perfiles de los candidatos.
    idx_global: índices globales en df_real.
    x_target:   (20,) — perfil objetivo.
    k:          número de componentes (2 o 3).
    """
    best_err = np.inf
    best_w   = None
    best_mez = None
    best_combo = None

    n = len(X_cand)
    for combo in itertools.combinations(range(n), k):
        X_sub = X_cand[list(combo)]
        w, mez, err = mezcla_bvls(X_sub, x_target)
        if err < best_err:
            best_err = err
            best_w   = w
            best_mez = mez
            best_combo = combo

    idx_sel = [int(idx_global[c]) for c in best_combo]
    return idx_sel, best_w, best_mez, best_err


# --- Construcción de fila de salida ----------------------------------------

def construir_fila(i, x_target, idx_global, w, mezcla, error,
                   df_real, fame_cols, modelos, df_gen, variante_label):
    """Crea una fila (dict) con perfil objetivo, perfil de la mezcla,
    propiedades predichas, error y componentes activos."""
    fila = {"generado_id": i, "variante": variante_label}

    # Perfiles objetivo y reconstruido
    for k_idx, fame in enumerate(fame_cols):
        fila[f"{fame}_gen"] = round(float(x_target[k_idx]), 2)
        fila[f"{fame}_mez"] = round(float(mezcla[k_idx]), 2)

    # Propiedades predichas (objetivo y mezcla)
    mezcla_df = pd.DataFrame([mezcla], columns=fame_cols)
    for prop in modelos:
        if prop in df_gen.columns:
            fila[f"{prop}_gen"] = round(float(df_gen.iloc[i][prop]), 3)
        fila[f"{prop}_mez"] = round(float(modelos[prop].predict(mezcla_df)[0]), 3)

    # Componentes con peso por encima del umbral
    comp_activos = []
    for j, idx in enumerate(idx_global):
        if w[j] > UMBRAL_PESO:
            r = df_real.iloc[idx]
            comp_activos.append({
                "peso":    round(float(w[j]), 4),
                "idx":     int(idx),
                "nombre":  r.get("Nombre"),
                "familia": r.get("Familia"),
            })

    fila["n_componentes"] = len(comp_activos)
    fila["error_mezcla"]  = round(error, 4)
    fila["componentes"]   = str(comp_activos)

    return fila


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Carga
    df_real = pd.read_pickle(DATA_FILE)
    df_gen  = pd.read_excel(GEN_FILE)
    modelos = joblib.load(MODELS_FILE)

    df_real.columns = df_real.columns.str.strip()
    df_gen.columns  = df_gen.columns.str.strip()

    fame_cols = [c for c in df_real.columns if c.startswith("C") and ":" in c]

    df_real[fame_cols] = (df_real[fame_cols]
                          .apply(pd.to_numeric, errors="coerce")
                          .fillna(0))
    df_gen[fame_cols]  = (df_gen[fame_cols]
                          .apply(pd.to_numeric, errors="coerce")
                          .fillna(0))

    X_real = df_real[fame_cols].values
    X_gen  = df_gen[fame_cols].values

    n_sol = len(X_gen)
    print(f"BBDD reales: {len(df_real)} biodiéseles")
    print(f"Frente Pareto: {n_sol} soluciones")
    print(f"Modelos: {list(modelos.keys())}")
    print(f"\nCalculando match directo y tres variantes (libre, ternaria, binaria)...")
    print(f"Combinaciones por solución: C({N_CANDIDATOS},2)="
          f"{len(list(itertools.combinations(range(N_CANDIDATOS), 2)))}, "
          f"C({N_CANDIDATOS},3)="
          f"{len(list(itertools.combinations(range(N_CANDIDATOS), 3)))}.\n")

    filas_libre   = []
    filas_ter     = []
    filas_bin     = []
    filas_resumen = []

    t0 = time.time()

    for i in range(n_sol):
        x_target = X_gen[i]
        distancias = np.linalg.norm(X_real - x_target, axis=1)
        idx_sorted = np.argsort(distancias)[:N_CANDIDATOS]
        X_cand = X_real[idx_sorted]

        # Match directo: el candidato más cercano, sin mezclar
        err_md = float(distancias[idx_sorted[0]])

        # Variante libre: BVLS sobre los 50 candidatos
        w_l, mez_l, err_l = mezcla_bvls(X_cand, x_target)
        fila_l = construir_fila(
            i, x_target, idx_sorted, w_l, mez_l, err_l,
            df_real, fame_cols, modelos, df_gen, "libre",
        )
        n_act_l = fila_l["n_componentes"]
        filas_libre.append(fila_l)

        # Variante ternaria: mejor mezcla de 3 componentes
        idx_t, w_t, mez_t, err_t = mejor_combinacion_k(
            X_cand, idx_sorted, x_target, k=3
        )
        fila_t = construir_fila(
            i, x_target, idx_t, w_t, mez_t, err_t,
            df_real, fame_cols, modelos, df_gen, "ternaria",
        )
        filas_ter.append(fila_t)

        # Variante binaria: mejor mezcla de 2 componentes
        idx_b, w_b, mez_b, err_b = mejor_combinacion_k(
            X_cand, idx_sorted, x_target, k=2
        )
        fila_b = construir_fila(
            i, x_target, idx_b, w_b, mez_b, err_b,
            df_real, fame_cols, modelos, df_gen, "binaria",
        )
        filas_bin.append(fila_b)

        # Fila del resumen comparativo
        filas_resumen.append({
            "generado_id":     i,
            "error_match_directo": round(err_md, 4),
            "error_libre":     round(err_l, 4),
            "n_comp_libre":    n_act_l,
            "error_ternaria":  round(err_t, 4),
            "error_binaria":   round(err_b, 4),
            "incremento_ter_vs_libre": round((err_t - err_l) / max(err_l, 1e-9), 4),
            "incremento_bin_vs_libre": round((err_b - err_l) / max(err_l, 1e-9), 4),
        })

        # Progreso con estimación del tiempo restante
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t0
            ratio = (i + 1) / n_sol
            eta = elapsed / ratio - elapsed
            print(f"  {i + 1:>3d}/{n_sol} ({100*ratio:5.1f}%) - "
                  f"t={elapsed:.0f}s, restante ~{eta:.0f}s")

    tiempo_total = time.time() - t0

    # Detalle por variante
    pd.DataFrame(filas_libre).to_excel(LIBRE_FILE, index=False)
    pd.DataFrame(filas_ter).to_excel(TER_FILE, index=False)
    pd.DataFrame(filas_bin).to_excel(BIN_FILE, index=False)
    print(f"\nGuardados:")
    print(f"  {LIBRE_FILE}")
    print(f"  {TER_FILE}")
    print(f"  {BIN_FILE}")

    # Resumen comparativo
    df_resumen = pd.DataFrame(filas_resumen)
    df_resumen.to_excel(RESUMEN_FILE, index=False)
    print(f"  {RESUMEN_FILE}")

    # Estadísticos globales para la memoria
    err_md = df_resumen["error_match_directo"].values
    err_l  = df_resumen["error_libre"].values
    err_t  = df_resumen["error_ternaria"].values
    err_b  = df_resumen["error_binaria"].values

    def pct_mejora(arr):
        # Porcentaje de soluciones en que la variante mejora al match directo
        return 100.0 * np.mean(arr < err_md)

    print("\n" + "=" * 60)
    print("ESTADÍSTICOS GLOBALES (error de ajuste por variante)")
    print("=" * 60)
    for label, arr in [("Match dir.", err_md), ("Libre", err_l),
                       ("Ternaria", err_t), ("Binaria", err_b)]:
        print(f"  {label:<11s}  media={arr.mean():.3f}  "
              f"mediana={np.median(arr):.3f}  "
              f"p95={np.percentile(arr, 95):.3f}  max={arr.max():.3f}")
    print(f"\n  Mejoran al match directo:  "
          f"libre {pct_mejora(err_l):.1f}%, "
          f"ternaria {pct_mejora(err_t):.1f}%, "
          f"binaria {pct_mejora(err_b):.1f}%")
    print(f"  Sobrecoste medio ternaria vs libre: "
          f"{100 * (err_t.mean() / err_l.mean() - 1):.2f}%")
    print(f"  Sobrecoste medio binaria vs libre:  "
          f"{100 * (err_b.mean() / err_l.mean() - 1):.2f}%")
    print(f"  Nº medio de componentes activos (libre): "
          f"{df_resumen['n_comp_libre'].mean():.2f}")

    # Meta txt
    with open(META_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("Mezclas - Resumen comparativo de variantes\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Soluciones procesadas:    {n_sol}\n")
        f.write(f"Candidatos por solución:  {N_CANDIDATOS}\n")
        f.write(f"Umbral componente activo: peso > {UMBRAL_PESO}\n")
        f.write(f"Tiempo total: {tiempo_total:.1f} s\n\n")
        f.write("Error de ajuste ||Aw - x_target||:\n")
        for label, arr in [("Match dir.", err_md), ("Libre", err_l),
                           ("Ternaria", err_t), ("Binaria", err_b)]:
            f.write(f"  {label:<11s}  media={arr.mean():.4f}  "
                    f"mediana={np.median(arr):.4f}  "
                    f"p95={np.percentile(arr, 95):.4f}  "
                    f"max={arr.max():.4f}\n")
        f.write(f"\nMejoran al match directo:\n")
        f.write(f"  Libre:    {pct_mejora(err_l):.1f}%\n")
        f.write(f"  Ternaria: {pct_mejora(err_t):.1f}%\n")
        f.write(f"  Binaria:  {pct_mejora(err_b):.1f}%\n")
        f.write(f"\nSobrecoste medio ternaria vs libre: "
                f"{100 * (err_t.mean() / err_l.mean() - 1):.2f}%\n")
        f.write(f"Sobrecoste medio binaria vs libre:  "
                f"{100 * (err_b.mean() / err_l.mean() - 1):.2f}%\n")
        f.write(f"\nNº medio de componentes activos (variante libre): "
                f"{df_resumen['n_comp_libre'].mean():.2f}\n")

    print(f"\nMeta guardado en: {META_FILE}")


if __name__ == "__main__":
    main()