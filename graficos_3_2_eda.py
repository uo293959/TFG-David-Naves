"""
Genera las figuras del apartado 3.2 (Análisis descriptivo).

Figuras:
  fig_3_1_boxplots_fames.png    : boxplots de los FAMEs de la BBDD.
  fig_3_2_presencia_fames.png   : nº de muestras con presencia por FAME, con
                                  el umbral de filtrado marcado.
  fig_3_3_histogramas_props.png : histogramas de CN, IV y CFPP.
  fig_3_4_correlaciones.png     : correlaciones entre las tres propiedades.

Lee el Excel original (sin preprocesar) a propósito: las figuras 3.1 y 3.2
muestran los FAMEs antes del filtrado para justificar visualmente la selección
de los que se conservan.

Requisitos: pandas, numpy, matplotlib, seaborn, scipy, openpyxl
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats


# --- Configuración ---------------------------------------------------------

INPUT_FILE = "BBDD_TFG.xlsx"
OUTPUT_DIR = "figuras"
DPI = 150

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11

# --- Separador decimal en coma (formato español) para los ejes -------------
from matplotlib.ticker import FuncFormatter

def _coma(x, pos):
    """Formatea números de eje con coma decimal (español)."""
    return ("%g" % x).replace(".", ",")

_COMA_FMT = FuncFormatter(_coma)

def aplicar_coma(ax):
    """Aplica coma decimal a los ejes X e Y de un axes."""
    ax.xaxis.set_major_formatter(_COMA_FMT)
    ax.yaxis.set_major_formatter(_COMA_FMT)

def aplicar_coma_y(ax):
    """Aplica coma decimal solo al eje Y (para ejes X categoricos)."""
    ax.yaxis.set_major_formatter(_COMA_FMT)

def num(v, dec=1):
    """Devuelve el número con coma decimal para las cajas de texto."""
    return f"{v:.{dec}f}".replace(".", ",")

# Paleta por tipo de saturación
COLOR_SAT  = "#3b6ea8"  # saturado
COLOR_MONO = "#d97757"  # monoinsaturado
COLOR_POLY = "#5fa86b"  # poliinsaturado


# --- Utilidades ------------------------------------------------------------

def clasificar_fame(fame):
    """Clasifica un FAME por su grado de insaturación a partir de CX:Y."""
    insat = int(fame.split(":")[1])
    if insat == 0:
        return "Saturado"
    elif insat == 1:
        return "Monoinsaturado"
    else:
        return "Poliinsaturado"


def color_por_tipo(fame):
    tipo = clasificar_fame(fame)
    return {"Saturado": COLOR_SAT,
            "Monoinsaturado": COLOR_MONO,
            "Poliinsaturado": COLOR_POLY}[tipo]


# --- Carga -----------------------------------------------------------------

df = pd.read_excel(INPUT_FILE)
df["Familia"] = df["Familia"].str.strip()   # corrige espacios terminales

fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
print(f"Total muestras: {len(df)}")
print(f"FAMEs detectados: {len(fame_cols)}")


# --- Figura 3.1: boxplots de los FAMEs -------------------------------------

fig, ax = plt.subplots(figsize=(14, 6))

data_box = [df[f].dropna().values for f in fame_cols]
colors   = [color_por_tipo(f) for f in fame_cols]

bp = ax.boxplot(
    data_box,
    patch_artist=True,
    showfliers=True,
    flierprops=dict(marker="o", markersize=3, markerfacecolor="gray",
                    markeredgecolor="gray", alpha=0.5),
    medianprops=dict(color="black", linewidth=1.2),
    boxprops=dict(linewidth=0.8),
    whiskerprops=dict(linewidth=0.8),
    capprops=dict(linewidth=0.8),
)

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticks(range(1, len(fame_cols) + 1))
ax.set_xticklabels(fame_cols, rotation=45, ha="right", fontsize=10)
ax.set_xlabel("FAME")
ax.set_ylabel("Composición (% en masa)")
plt.yticks(fontsize=11)
aplicar_coma_y(ax)

legend_elements = [
    Patch(facecolor=COLOR_SAT,  alpha=0.7, label="Saturado"),
    Patch(facecolor=COLOR_MONO, alpha=0.7, label="Monoinsaturado"),
    Patch(facecolor=COLOR_POLY, alpha=0.7, label="Poliinsaturado"),
]
ax.legend(handles=legend_elements,
          loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3,
          framealpha=0.95, frameon=True)
ax.set_ylim(bottom=-2)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_1_boxplots_fames.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.1 generada")


# --- Figura 3.2: presencia por FAME (umbral de filtrado) -------------------
# Se cuenta presencia como nº de muestras con valor medido (no nulo), que es
# el mismo criterio del filtro en excel_a_dataset.py: así el umbral marcado en
# la figura coincide exactamente con los FAMEs que finalmente se conservan.

presence = {f: df[f].notna().sum() for f in fame_cols}
presence_df = pd.DataFrame(list(presence.items()), columns=["FAME", "n_muestras"])
presence_df["color"] = presence_df["FAME"].apply(color_por_tipo)
presence_df = presence_df.sort_values("n_muestras", ascending=True)

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(
    presence_df["FAME"],
    presence_df["n_muestras"],
    color=presence_df["color"],
    alpha=0.75,
    edgecolor="black",
    linewidth=0.5,
)

ax.axvline(x=10, color="red", linestyle="--", linewidth=1.5, alpha=0.8)

for bar, val in zip(bars, presence_df["n_muestras"]):
    ax.text(val + 5, bar.get_y() + bar.get_height() / 2, str(val),
            va="center", fontsize=8.5)

ax.set_xlabel("Número de muestras con valor medido")
ax.set_ylabel("FAME")
ax.tick_params(labelsize=9.5)
ax.xaxis.set_major_formatter(_COMA_FMT)

legend_elements = [
    Patch(facecolor=COLOR_SAT,  alpha=0.75, label="Saturado"),
    Patch(facecolor=COLOR_MONO, alpha=0.75, label="Monoinsaturado"),
    Patch(facecolor=COLOR_POLY, alpha=0.75, label="Poliinsaturado"),
    plt.Line2D([0], [0], color="red", linestyle="--", linewidth=1.5,
               label="Umbral ≥10 muestras"),
]
ax.legend(handles=legend_elements, loc="center right", framealpha=0.95)
ax.set_xlim(0, presence_df["n_muestras"].max() * 1.15)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_2_presencia_fames.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.2 generada")


# --- Figura 3.3: histogramas de CN, IV y CFPP ------------------------------

df_props = df.rename(columns={
    "Cetane Number":                   "CN",
    "Indice Yodo [gI2/100g]":          "IV",
    "Cold filter plugging point [C]":  "CFPP",
})

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

cn = df_props["CN"].dropna()
ax = axes[0]
ax.hist(cn, bins=30, color=COLOR_SAT, alpha=0.75, edgecolor="black", linewidth=0.5)
ax.axvline(x=51, color="red", linestyle="--", linewidth=1.5, alpha=0.8,
           label="EN 14214: CN ≥ 51")
ax.set_xlabel("Número de cetano (CN)")
ax.set_ylabel("Frecuencia")
ax.set_title(f"CN (n = {len(cn)})")
ax.tick_params(labelsize=10.5)
aplicar_coma(ax)
ax.legend(loc="upper right", fontsize=9)
ax.text(0.02, 0.95,
        f"Media: {num(cn.mean())}\nMín: {num(cn.min())}\nMáx: {num(cn.max())}",
        transform=ax.transAxes, fontsize=10.5, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8,
                  edgecolor="gray"))

iv = df_props["IV"].dropna()
ax = axes[1]
ax.hist(iv, bins=30, color=COLOR_POLY, alpha=0.75, edgecolor="black", linewidth=0.5)
ax.axvline(x=120, color="red", linestyle="--", linewidth=1.5, alpha=0.8,
           label="EN 14214: IV ≤ 120")
ax.set_xlabel("Índice de yodo (g I$_2$ / 100 g)")
ax.set_ylabel("Frecuencia")
ax.set_title(f"IV (n = {len(iv)})")
ax.tick_params(labelsize=10.5)
aplicar_coma(ax)
ax.legend(loc="upper right", fontsize=9)
ax.text(0.02, 0.95,
        f"Media: {num(iv.mean())}\nMín: {num(iv.min())}\nMáx: {num(iv.max())}",
        transform=ax.transAxes, fontsize=10.5, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8,
                  edgecolor="gray"))

cfpp = df_props["CFPP"].dropna()
ax = axes[2]
ax.hist(cfpp, bins=30, color=COLOR_MONO, alpha=0.75, edgecolor="black", linewidth=0.5)
ax.axvline(x=0, color="black", linestyle=":", linewidth=1, alpha=0.5)
ax.set_xlabel("CFPP (°C)")
ax.set_ylabel("Frecuencia")
ax.set_title(f"CFPP (n = {len(cfpp)})")
ax.tick_params(labelsize=10.5)
aplicar_coma(ax)
ax.text(0.02, 0.95,
        f"Media: {num(cfpp.mean())}\nMín: {num(cfpp.min())}\nMáx: {num(cfpp.max())}",
        transform=ax.transAxes, fontsize=10.5, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8,
                  edgecolor="gray"))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_3_histogramas_props.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.3 generada")


# --- Figura 3.4: correlaciones entre propiedades ---------------------------

df_complete = df_props[["CN", "IV", "CFPP"]].dropna()
print(f"Muestras con CN, IV y CFPP simultáneamente: {len(df_complete)}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

pairs = [("CN",  "IV",   COLOR_SAT),
         ("CN",  "CFPP", COLOR_POLY),
         ("IV",  "CFPP", COLOR_MONO)]

units = {"CN": "",
         "IV": " (g I$_2$/100 g)",
         "CFPP": " (°C)"}

for ax, (x, y, color) in zip(axes, pairs):
    ax.scatter(df_complete[x], df_complete[y], c=color, alpha=0.6, s=30,
               edgecolor="black", linewidth=0.3)
    sns.regplot(data=df_complete, x=x, y=y, ax=ax, scatter=False,
                color="black",
                line_kws={"linewidth": 1.5, "linestyle": "--"})

    ax.set_xlabel(f"{x}{units[x]}")
    ax.set_ylabel(f"{y}{units[y]}")

    r, p = stats.pearsonr(df_complete[x], df_complete[y])
    p_txt = "< 0,001" if p < 0.001 else f"= {num(p,3)}"
    ax.text(0.05, 0.95, f"r = {num(r,2)}\np {p_txt}",
            transform=ax.transAxes, fontsize=9.5, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9,
                      edgecolor="gray"))
    ax.set_title(f"{x} vs {y}")
    aplicar_coma(ax)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_3_4_correlaciones.png"),
            dpi=DPI, bbox_inches="tight")
plt.close()
print("-> Figura 3.4 generada")


# --- Resumen descriptivo (informativo) -------------------------------------

print("\n" + "=" * 60)
print("RESUMEN DESCRIPTIVO PARA LA MEMORIA")
print("=" * 60)
print(f"\nCN   - n={len(cn):4d}, media={cn.mean():6.1f}, std={cn.std():5.1f}, "
      f"min={cn.min():6.1f}, max={cn.max():6.1f}")
print(f"IV   - n={len(iv):4d}, media={iv.mean():6.1f}, std={iv.std():5.1f}, "
      f"min={iv.min():6.1f}, max={iv.max():6.1f}")
print(f"CFPP - n={len(cfpp):4d}, media={cfpp.mean():6.1f}, std={cfpp.std():5.1f}, "
      f"min={cfpp.min():6.1f}, max={cfpp.max():6.1f}")
print(f"\nCorrelaciones de Pearson (n = {len(df_complete)}):")
print(df_complete.corr().round(2).to_string())