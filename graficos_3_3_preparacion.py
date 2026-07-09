"""
Genera las figuras del apartado 3.3 (Preparación del conjunto de datos).

Figuras:
  fig_3_5_disponibilidad_props.png : muestras por combinación de propiedades
                                     disponibles.
  fig_3_6_outlier_thevetia.png     : CN de las muestras de Thevetia peruviana,
                                     destacando el valor atípico.

Lee el Excel original (sin preprocesar), ya que este apartado documenta
precisamente los pasos de preparación previos al filtrado.

Requisitos: pandas, numpy, matplotlib, seaborn, openpyxl
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch


# --- Configuración ---------------------------------------------------------

INPUT_FILE = "BBDD_TFG.xlsx"
OUTPUT_DIR = "figuras"
DPI = 150

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11

# --- Separador decimal en coma (formato español) ---------------------------
from matplotlib.ticker import FuncFormatter

def _coma(x, pos):
    return ("%g" % x).replace(".", ",")

_COMA_FMT = FuncFormatter(_coma)

def aplicar_coma_y(ax):
    """Coma decimal solo en el eje Y (para ejes X categóricos)."""
    ax.yaxis.set_major_formatter(_COMA_FMT)

def aplicar_coma_x(ax):
    """Coma decimal solo en el eje X (para ejes Y categóricos)."""
    ax.xaxis.set_major_formatter(_COMA_FMT)

def num(v, dec=1):
    return f"{v:.{dec}f}".replace(".", ",")

# Paleta coherente con las figuras anteriores
COLOR_SAT  = "#3b6ea8"   # azul: incluye las 3 propiedades clave
COLOR_MONO = "#d97757"   # naranja: solo PP/CP, no usadas
COLOR_POLY = "#5fa86b"   # verde: al menos una clave
COLOR_GRAY = "#888888"


# --- Carga -----------------------------------------------------------------

df = pd.read_excel(INPUT_FILE)
df["Familia"] = df["Familia"].str.strip()

df = df.rename(columns={
    "Cetane Number":                  "CN",
    "Indice Yodo [gI2/100g]":         "IV",
    "Cold filter plugging point [C]": "CFPP",
    "Pour Point [ºC]":                "PP",
    "Cloud Point [C]":                "CP",
})

print(f"Total muestras: {len(df)}")


# --- Figura 3.5: disponibilidad de propiedades -----------------------------
# Número de muestras por combinación de propiedades disponibles. El color
# refleja la relevancia para este trabajo: azul si incluye las tres clave
# (CN+IV+CFPP), verde si incluye al menos una, naranja si solo PP/CP, gris
# para el resto.

prop_keys = ["CN", "IV", "CFPP", "PP", "CP"]
clave     = ["CN", "IV", "CFPP"]

def combinacion(row):
    presentes = [p for p in prop_keys if pd.notna(row[p])]
    if not presentes:
        return "(ninguna)"
    return " + ".join(presentes)

df["combinacion"] = df[prop_keys].apply(combinacion, axis=1)
counts = df["combinacion"].value_counts()

# Para no saturar el gráfico: las combinaciones con las tres clave se
# conservan siempre (son las relevantes), y las demás solo si superan el
# umbral; el resto se agrupa en "Otras combinaciones".
UMBRAL = 5

def incluye_tres_clave(label):
    if "Otras" in label or "ninguna" in label:
        return False
    presentes = [p.strip() for p in label.split(" + ")]
    return all(p in presentes for p in clave)

mask_clave  = counts.index.to_series().apply(incluye_tres_clave)
mask_umbral = counts >= UMBRAL

top = counts[mask_clave | mask_umbral].copy()
otras_n = counts[~(mask_clave | mask_umbral)].sum()
if otras_n > 0:
    top["Otras combinaciones"] = otras_n
top = top.sort_values(ascending=True)

def color_combinacion(label):
    if "Otras" in label or "ninguna" in label:
        return COLOR_GRAY
    presentes = [p.strip() for p in label.split(" + ")]
    if all(p in presentes for p in clave):
        return COLOR_SAT
    if any(p in presentes for p in clave):
        return COLOR_POLY
    return COLOR_MONO

colors = [color_combinacion(lbl) for lbl in top.index]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(top.index, top.values, color=colors, alpha=0.85,
               edgecolor="black", linewidth=0.5)

for bar, val in zip(bars, top.values):
    ax.text(val + 5, bar.get_y() + bar.get_height() / 2, str(val),
            va="center", fontsize=9)

ax.set_xlabel("Número de muestras")
ax.set_ylabel("Combinación de propiedades disponibles")
aplicar_coma_x(ax)

legend_elements = [
    Patch(facecolor=COLOR_SAT,  alpha=0.85,
          label="Incluye CN + IV + CFPP (relevantes para este TFG)"),
    Patch(facecolor=COLOR_POLY, alpha=0.85,
          label="Incluye al menos una de las tres clave"),
    Patch(facecolor=COLOR_MONO, alpha=0.85,
          label="Solo PP y/o CP (no utilizadas)"),
    Patch(facecolor=COLOR_GRAY, alpha=0.85,
          label="Otras / ninguna"),
]
ax.legend(handles=legend_elements, loc="center right", framealpha=0.95,
          fontsize=9)
ax.set_xlim(0, top.values.max() * 1.15)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_5_disponibilidad_props.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.5 generada")

print("\nDesglose de combinaciones de propiedades:")
print(counts.to_string())


# --- Figura 3.6: outlier de Thevetia peruviana -----------------------------
# CN de las muestras de Thevetia peruviana. El valor de 123,25 queda fuera del
# rango de su propia especie (las demás muestras están entre 57 y 77), lo que
# justifica su eliminación, documentada en este mismo apartado.

# Mismo criterio que excel_a_dataset.py: se identifica la especie por 'Nombre',
# de modo que la figura muestra exactamente las muestras cuyo CN se anula.
mask_thev = df["Nombre"] == "Thevetia peruviana"
thev = df[mask_thev].copy()
thev_cn = thev["CN"].dropna().values

normales = thev_cn[thev_cn < 100]
outlier  = thev_cn[thev_cn > 100]

if len(thev_cn) == 0 or len(outlier) == 0 or len(normales) == 0:
    raise SystemExit(
        "No se localizaron las muestras esperadas de Thevetia peruviana "
        "(con un CN > 100 y el resto < 100). Revisa el valor de 'Nombre' en "
        "el Excel para esta especie."
    )

print(f"\nMuestras de Thevetia: {len(thev)}")
print(f"  Valores CN: {sorted(thev_cn.tolist())}")
print(f"  Rango normal: [{normales.min():.2f}, {normales.max():.2f}]")
print(f"  Outlier: {outlier[0]:.2f}")

fig, ax = plt.subplots(figsize=(7, 6))

# Jitter pequeño para separar los puntos individuales
y_jitter = np.random.RandomState(42).uniform(-0.05, 0.05, size=len(thev_cn))
x_pos = np.ones_like(thev_cn) + y_jitter
colores_pts = ["red" if v > 100 else COLOR_SAT for v in thev_cn]

ax.scatter(x_pos, thev_cn, c=colores_pts, s=120, alpha=0.85,
           edgecolor="black", linewidth=0.8, zorder=3)

ax.axhspan(normales.min() - 2, normales.max() + 2,
           color=COLOR_SAT, alpha=0.12,
           label=f"Rango normal de la especie [{num(normales.min())}, {num(normales.max())}]")

ax.axhline(y=np.median(normales), color=COLOR_SAT, linestyle="--",
           linewidth=1.2, alpha=0.6,
           label=f"Mediana muestras normales: {num(np.median(normales))}")

ax.annotate(
    f"CN = {num(outlier[0], 2)}",
    xy=(1, outlier[0]),
    xytext=(1.35, outlier[0]),
    fontsize=10, color="darkred", fontweight="bold", ha="left", va="center",
    arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
)

# Anotar las muestras normales, separándolas en vertical si se solapan
normales_sorted = sorted(normales)
y_anteriores = []
MIN_GAP = 4.0

for v in normales_sorted:
    y_text = v
    if y_anteriores and (y_text - y_anteriores[-1]) < MIN_GAP:
        y_text = y_anteriores[-1] + MIN_GAP
    y_anteriores.append(y_text)

    ax.annotate(f"{num(v, 2)}",
                xy=(1, v),
                xytext=(0.65, y_text),
                fontsize=9, color="black", ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.6,
                                alpha=0.5) if abs(y_text - v) > 0.5 else None)

ax.set_xticks([1])
ax.set_xticklabels(["Thevetia peruviana"], style="italic")
ax.set_xlim(0.4, 1.7)
ax.set_ylim(40, 140)
ax.set_ylabel("Número de cetano (CN)")
aplicar_coma_y(ax)
ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_6_outlier_thevetia.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.6 generada")


# --- Cifras relevantes para la redacción -----------------------------------
# Nota: son cifras del Excel original, antes de anular el CN de Thevetia. Por
# eso el recuento de CN es el previo (485); tras la limpieza queda en 484.

print("\n" + "=" * 60)
print("CIFRAS RELEVANTES PARA LA REDACCIÓN (datos sin preprocesar)")
print("=" * 60)

for p in ["CN", "IV", "CFPP", "PP", "CP"]:
    n = df[p].notna().sum()
    print(f"  Muestras con {p}: {n}")

mask_3 = df[["CN", "IV", "CFPP"]].notna().all(axis=1)
mask_5 = df[["CN", "IV", "CFPP", "PP", "CP"]].notna().all(axis=1)
print(f"\n  Muestras con las 3 propiedades clave (CN+IV+CFPP): {mask_3.sum()}")
print(f"  Muestras con las 5 propiedades: {mask_5.sum()}")
print(f"  Muestras sin ninguna propiedad: {(df[prop_keys].isna().all(axis=1)).sum()}")

fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
suma = df[fame_cols].sum(axis=1, skipna=True)
print(f"\n  Suma de FAMEs por muestra: min={suma.min():.2f}, max={suma.max():.2f}, "
      f"media={suma.mean():.2f}")

out_row = df[(df["Nombre"] == "Thevetia peruviana") & (df["CN"] > 100)]
if not out_row.empty:
    cn_val = out_row["CN"].iloc[0]
    print(f"\n  Outlier Thevetia: CN = {cn_val:.2f}")
    otras = df[(df["Nombre"] == "Thevetia peruviana") & (df["CN"] < 100)]["CN"].values
    print(f"  Otras muestras de Thevetia: CN entre {otras.min():.2f} y {otras.max():.2f}")