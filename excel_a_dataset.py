"""
Preprocesado del Excel original a un dataset limpio listo para los modelos.

Operaciones, en este orden:
  1. Limpieza de la columna 'Familia' (espacios sobrantes).
  2. Corrección del outlier de Cetane Number en Thevetia peruviana.
  3. Filtrado de columnas FAME poco representadas.
  4. Imputación a 0 de los FAMEs sin valor (no detectado).
  5. Normalización de cada perfil FAME a suma 100.

Entrada : BBDD_TFG.xlsx  (646 muestras x 43 columnas: 2 ID + 36 FAMEs + 5 propiedades)
Salida  : DATOS/DATOS_para_modelos_predictivos_filtro10.pkl
"""

import os
import numpy as np
import pandas as pd


# --- Configuración ---------------------------------------------------------

INPUT_FILE  = "BBDD_TFG.xlsx"
OUTPUT_DIR  = "DATOS"
OUTPUT_FILE = "DATOS_para_modelos_predictivos_filtro10.pkl"

THRESHOLD_FAME = 10   # mínimo de muestras con valor para conservar un FAME

# Las cinco propiedades del Excel. Las conservo todas en el dataset de salida
# aunque en el trabajo solo modele tres (CN, IV y CFPP); PP y CP quedan para
# estudios posteriores.
TARGETS = [
    "Pour Point [ºC]",
    "Cold filter plugging point [C]",
    "Cloud Point [C]",
    "Cetane Number",
    "Indice Yodo [gI2/100g]",
]


# --- Carga -----------------------------------------------------------------

df = pd.read_excel(INPUT_FILE)
print(f"Dataset original: {df.shape}")


# --- 1) Limpieza de la columna Familia -------------------------------------
# En el Excel hay familias con espacios al final ('Brassica ' frente a
# 'Brassica') que se cuentan como categorías distintas e inflan el número de
# familias únicas. Un strip() aquí las unifica para todo lo que viene después.

n_fam_antes = df["Familia"].nunique(dropna=True)
df["Familia"] = df["Familia"].astype(str).str.strip()
n_fam_despues = df["Familia"].nunique(dropna=True)
print(f"Familias antes / después de strip(): {n_fam_antes} -> {n_fam_despues}")


# --- 2) Outlier de Thevetia peruviana --------------------------------------
# La muestra de Thevetia peruviana con CN = 123,25 no tiene sentido físico
# (el resto de muestras de la especie se mueven entre 57 y 77). Anulo solo el
# Cetane Number y mantengo intactos su perfil FAME y las demás propiedades.
# Uso np.nan (no pd.NA) para que la columna siga siendo numérica.

mask_outlier = (df["Nombre"] == "Thevetia peruviana") & (df["Cetane Number"] > 100)
df.loc[mask_outlier, "Cetane Number"] = np.nan
print(f"Outliers de CN corregidos: {mask_outlier.sum()}")


# --- 3) Filtrado de columnas FAME ------------------------------------------
# Me quedo con los FAMEs medidos en al menos THRESHOLD_FAME muestras; los más
# raros aportan poca señal y desestabilizan el clustering posterior. El conteo
# se hace ahora, antes de imputar, para contar solo medidas reales.

fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
fame_cols_filtradas = [
    c for c in fame_cols if df[c].notna().sum() >= THRESHOLD_FAME
]
print(f"FAMEs antes / después del filtrado (>={THRESHOLD_FAME}): "
      f"{len(fame_cols)} -> {len(fame_cols_filtradas)}")


# --- 4) Imputación de FAMEs a 0 --------------------------------------------
# En un FAME, la ausencia de valor significa que no se detectó: lo trato como 0.

df[fame_cols_filtradas] = df[fame_cols_filtradas].fillna(0)


# --- 5) Normalización a suma 100 -------------------------------------------
# Tras descartar los FAMEs raros, reescalo cada perfil para que los FAMEs
# conservados sumen 100. La máscara evita dividir por cero en perfiles vacíos
# sin llegar a eliminar la fila.

row_sum = df[fame_cols_filtradas].sum(axis=1)
mask_valid = row_sum > 0
df.loc[mask_valid, fame_cols_filtradas] = (
    df.loc[mask_valid, fame_cols_filtradas]
      .div(row_sum[mask_valid], axis=0)
    * 100
)


# --- Dataset final ---------------------------------------------------------

df_out = df[fame_cols_filtradas + TARGETS + ["Familia", "Nombre"]].copy()
print(f"Dataset final: {df_out.shape}")


# --- Comprobaciones --------------------------------------------------------
# No se debe perder ninguna fila, y las sumas de FAMEs deben quedar en ~100.

assert len(df_out) == 646, "Se han perdido filas en el preprocesado"
suma_final = df_out[fame_cols_filtradas].sum(axis=1)
print(f"Suma FAMEs por muestra tras normalizar: "
      f"min={suma_final.min():.2f}, max={suma_final.max():.2f}, "
      f"media={suma_final.mean():.2f}")


# --- Guardado --------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
df_out.to_pickle(output_path)
print(f"\nGuardado en: {output_path}")