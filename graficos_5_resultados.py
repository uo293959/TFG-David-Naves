"""
Genera todas las figuras del Capítulo 5 (Resultados).

Lee los resultados ya calculados por los scripts del proceso (no recalcula
nada que no sea estrictamente de presentación): la convergencia del HV se toma
del xlsx del genético, las predicciones out-of-fold del de train_ml, y las
mezclas y el clustering de sus respectivos archivos.

Entradas (en DATOS/ y RESULTADOS/):
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl
  RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx
  RESULTADOS/cv_predicciones_out_of_fold.xlsx
  RESULTADOS/pareto_filtro10.xlsx
  RESULTADOS/hipervolumen_por_generacion.xlsx
  RESULTADOS/mezclas_resumen_comparativo.xlsx
  RESULTADOS/mezclas_variante_libre.xlsx
  RESULTADOS/clusters_PCA_2D.xlsx
  RESULTADOS/clusters_PCA_5D.xlsx
  RESULTADOS/clusters_familias_top.xlsx
  RESULTADOS/pca5_model.joblib
  RESULTADOS/pca2_model.joblib

Salidas (en figuras/): fig_5_1 ... fig_5_12, con los nombres que referencia
la memoria (la figura 5.9 se divide en fig_5_9a y fig_5_9b por legibilidad). Además, pareto_clusters_meta.txt con el reparto del frente por
cluster (el 53,3 %), para dejar ese resultado documentado fuera del gráfico.
"""

import os
import ast
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --- Configuración ---------------------------------------------------------

OUTPUT_DIR = "figuras"
DPI        = 150

DATA_FILE    = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
CV_FILE      = "RESULTADOS/RESULTADOS_modelos_CV_filtro10.xlsx"
PRED_FILE    = "RESULTADOS/cv_predicciones_out_of_fold.xlsx"
PARETO_FILE  = "RESULTADOS/pareto_filtro10.xlsx"
HV_FILE      = "RESULTADOS/hipervolumen_por_generacion.xlsx"
RESUMEN_FILE = "RESULTADOS/mezclas_resumen_comparativo.xlsx"
LIBRE_FILE   = "RESULTADOS/mezclas_variante_libre.xlsx"
PCA2D_FILE   = "RESULTADOS/clusters_PCA_2D.xlsx"
PCA5D_FILE   = "RESULTADOS/clusters_PCA_5D.xlsx"
TOP_FAM_FILE = "RESULTADOS/clusters_familias_top.xlsx"
PCA5_MODEL   = "RESULTADOS/pca5_model.joblib"
PCA2_MODEL   = "RESULTADOS/pca2_model.joblib"

# Estilo común
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11

# --- Separador decimal en coma (formato español) ---------------------------
from matplotlib.ticker import FuncFormatter

def _coma(x, pos):
    return ("%g" % x).replace(".", ",")

_COMA_FMT = FuncFormatter(_coma)

def aplicar_coma(ax):
    """Coma decimal en ambos ejes (para ejes numéricos)."""
    ax.xaxis.set_major_formatter(_COMA_FMT)
    ax.yaxis.set_major_formatter(_COMA_FMT)

def aplicar_coma_y(ax):
    """Coma decimal solo en el eje Y (para ejes X categóricos)."""
    ax.yaxis.set_major_formatter(_COMA_FMT)

def aplicar_coma_x(ax):
    """Coma decimal solo en el eje X (para ejes Y categóricos)."""
    ax.xaxis.set_major_formatter(_COMA_FMT)

def num(v, dec=1):
    return f"{v:.{dec}f}".replace(".", ",")

# Paleta coherente con las figuras del Capítulo 3
COLOR_SAT  = "#3b6ea8"
COLOR_MONO = "#d97757"
COLOR_POLY = "#5fa86b"
COLOR_GRAY = "#888888"

TARGET_SHORT = {
    "Cetane Number":                  "CN",
    "Indice Yodo [gI2/100g]":         "IV",
    "Cold filter plugging point [C]": "CFPP",
}


# --- Fase 1: modelos -------------------------------------------------------

def fig_5_1_heatmap_modelos(df_cv):
    df_cv = df_cv.copy()
    df_cv["target_short"] = df_cv["target"].map(TARGET_SHORT)

    orden_modelos = ["Ridge", "DecisionTree", "RandomForest",
                     "XGBoost", "SVR_RBF", "Dummy"]
    orden_targets = ["CN", "IV", "CFPP"]

    r2_pivot  = (df_cv.pivot(index="modelo", columns="target_short", values="R2")
                      .reindex(orden_modelos)[orden_targets])
    mse_pivot = (df_cv.pivot(index="modelo", columns="target_short", values="MSE")
                      .reindex(orden_modelos)[orden_targets])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.heatmap(r2_pivot, annot=True, fmt=".3f", cmap="RdYlGn",
                center=0, vmin=-0.1, vmax=1.0, ax=axes[0],
                cbar_kws={"label": "R²"}, linewidths=0.5, linecolor="white")
    axes[0].set_title("Coeficiente de determinación (R²)")
    axes[0].set_xlabel("Propiedad"); axes[0].set_ylabel("Modelo")

    sns.heatmap(mse_pivot, annot=True, fmt=".1f", cmap="RdYlGn_r",
                norm=plt.matplotlib.colors.LogNorm(), ax=axes[1],
                cbar_kws={"label": "MSE"}, linewidths=0.5, linecolor="white")
    axes[1].set_title("Error cuadrático medio (MSE, escala log)")
    axes[1].set_xlabel("Propiedad"); axes[1].set_ylabel("Modelo")

    plt.suptitle("Fase 1 - Rendimiento de los modelos por propiedad",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_1_heatmap_modelos.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_1_heatmap_modelos.png")


def fig_5_2_scatter_pred_real(df_cv, df_pred):
    """Usa las predicciones out-of-fold guardadas por train_ml.py, de modo
    que la nube de puntos corresponde exactamente al R² de la Tabla 5.1."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    units = {"Cetane Number": "", "Indice Yodo [gI2/100g]": " (g I₂/100g)",
             "Cold filter plugging point [C]": " (°C)"}
    colores = {"Cetane Number": COLOR_SAT, "Indice Yodo [gI2/100g]": COLOR_POLY,
               "Cold filter plugging point [C]": COLOR_MONO}

    for ax, target in zip(axes, ["Cetane Number",
                                  "Indice Yodo [gI2/100g]",
                                  "Cold filter plugging point [C]"]):
        best = df_cv[df_cv["target"] == target].sort_values("MSE").iloc[0]
        name = best["modelo"]

        sub = df_pred[(df_pred["target"] == target) & (df_pred["modelo"] == name)]
        y, y_pred = sub["y_real"].values, sub["y_pred"].values

        short = TARGET_SHORT[target]
        ax.scatter(y, y_pred, c=colores[target], alpha=0.55, s=28,
                   edgecolor="black", linewidth=0.3)
        lo, hi = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.7, label="y = ŷ")

        ax.set_xlabel(f"Valor experimental {short}{units[target]}")
        ax.set_ylabel(f"Predicción {short}{units[target]}")
        aplicar_coma(ax)
        ax.set_title(f"{short}: {name}  (n={len(y)})")
        ax.text(0.05, 0.95,
                f"R² = {num(best['R2'],3)}\nMAE = {num(best['MAE'],2)}\nMSE = {num(best['MSE'],2)}",
                transform=ax.transAxes, fontsize=10, va="top",
                bbox=dict(boxstyle="round", facecolor="white",
                          alpha=0.9, edgecolor="gray"))
        ax.legend(loc="lower right", fontsize=9)

    plt.suptitle("Fase 1 - Predicción out-of-fold del mejor modelo por propiedad",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_2_scatter_pred_real.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_2_scatter_pred_real.png")


# --- Fase 2: NSGA-II -------------------------------------------------------

def fig_5_3_convergencia_hv(df_hv):
    """Lee la curva de HV ya calculada por genetico.py (con el ref_point
    corregido). No recalcula el hipervolumen aquí."""
    gens   = df_hv["generacion"].values
    hv     = df_hv["hipervolumen"].values
    hv_ini, hv_fin = hv[0], hv[-1]

    # Primera generación que llega al 99 % del HV final
    gen_conv = int(df_hv.loc[df_hv["hv_normalizado"] >= 0.99, "generacion"].iloc[0])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gens, hv, color=COLOR_SAT, linewidth=2)
    ax.fill_between(gens, hv, alpha=0.15, color=COLOR_SAT)
    ax.axvline(x=gen_conv, color="red", linestyle="--", alpha=0.7,
               label=f"99 % del HV final: gen {gen_conv}")

    ax.set_xlabel("Generación"); ax.set_ylabel("Hipervolumen")
    aplicar_coma(ax)
    ax.set_title("Fase 2 - Convergencia del NSGA-II")
    ax.legend(loc="lower right", fontsize=10)
    ax.text(0.02, 0.95,
            f"HV inicial: {num(hv_ini)}\n"
            f"HV final:   {num(hv_fin)}\n"
            f"Ganancia: ×{num(hv_fin / max(hv_ini, 1e-6),2)}",
            transform=ax.transAxes, fontsize=9.5, va="top", family="monospace",
            bbox=dict(boxstyle="round", facecolor="white",
                      alpha=0.95, edgecolor="gray"))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_3_convergencia_hv.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_3_convergencia_hv.png")


def _calcular_extremos(df_pareto):
    cn   = df_pareto["Cetane Number"].values
    iv   = df_pareto["Indice Yodo [gI2/100g]"].values
    cfpp = df_pareto["Cold filter plugging point [C]"].values

    idx_max_cn   = int(df_pareto["Cetane Number"].idxmax())
    idx_min_iv   = int(df_pareto["Indice Yodo [gI2/100g]"].idxmin())
    idx_min_cfpp = int(df_pareto["Cold filter plugging point [C]"].idxmin())

    cn_n   = (cn - cn.min()) / (cn.max() - cn.min())
    iv_n   = 1 - (iv - iv.min()) / (iv.max() - iv.min())
    cfpp_n = 1 - (cfpp - cfpp.min()) / (cfpp.max() - cfpp.min())
    idx_compromise = int((cn_n + iv_n + cfpp_n).argmax())

    return {
        idx_max_cn:     ("Máx CN",     "red"),
        idx_min_iv:     ("Mín IV",     "orange"),
        idx_min_cfpp:   ("Mín CFPP",   "blue"),
        idx_compromise: ("Compromiso", "magenta"),
    }


def fig_5_4_pareto_2d(df_pareto):
    cn   = df_pareto["Cetane Number"].values
    iv   = df_pareto["Indice Yodo [gI2/100g]"].values
    cfpp = df_pareto["Cold filter plugging point [C]"].values
    extremos = _calcular_extremos(df_pareto)

    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(iv, cfpp, c=cn, cmap="viridis", s=45, alpha=0.8,
                    edgecolor="black", linewidth=0.2)

    for idx, (label, color) in extremos.items():
        ax.scatter([iv[idx]], [cfpp[idx]],
                   c=color, s=220, marker="*", edgecolor="black", linewidth=1.0,
                   label=f"{label}: CN={num(cn[idx])}, IV={num(iv[idx])}, CFPP={num(cfpp[idx])}",
                   zorder=10)

    ax.set_xlabel("Índice de yodo (g I₂/100g)")
    ax.set_ylabel("CFPP (°C)")
    aplicar_coma(ax)
    ax.set_title(f"Fase 2 - Frente de Pareto (n = {len(df_pareto)} soluciones)",
                 pad=14)

    cbar = plt.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label("Número de cetano (CN)", rotation=270, labelpad=16)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_4_pareto_2d.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_4_pareto_2d.png")


def fig_5_5_pareto_2d(df_pareto):
    extremos = _calcular_extremos(df_pareto)
    pairs = [
        ("Indice Yodo [gI2/100g]",         "Cetane Number",
         COLOR_SAT,  "IV (g I₂/100g)", "CN", "IV vs CN"),
        ("Cold filter plugging point [C]", "Cetane Number",
         COLOR_POLY, "CFPP (°C)",      "CN", "CFPP vs CN"),
        ("Indice Yodo [gI2/100g]",         "Cold filter plugging point [C]",
         COLOR_MONO, "IV (g I₂/100g)", "CFPP (°C)", "IV vs CFPP"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (xcol, ycol, color, xlabel, ylabel, title) in zip(axes, pairs):
        ax.scatter(df_pareto[xcol], df_pareto[ycol], c=color,
                   alpha=0.55, s=25, edgecolor="black", linewidth=0.2)
        for idx, (label, c) in extremos.items():
            ax.scatter([df_pareto.loc[idx, xcol]], [df_pareto.loc[idx, ycol]],
                       c=c, s=180, marker="*", edgecolor="black", linewidth=0.8,
                       zorder=10, label=label)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
        aplicar_coma(ax)
        if title == "IV vs CN":
            ax.legend(loc="lower right", fontsize=8)

    plt.suptitle("Fase 2 - Proyecciones 2D del frente de Pareto",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_5_pareto_2d.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_5_pareto_2d.png")


# --- Fase 3: mezclas -------------------------------------------------------

def fig_5_6_errores(df_resumen):
    """Distribución del error de las cuatro estrategias: match directo y las
    tres variantes de formulación."""
    estrategias = [
        ("error_match_directo", "Match directo", COLOR_GRAY),
        ("error_libre",         "BVLS libre",    COLOR_SAT),
        ("error_ternaria",      "BVLS ternaria", COLOR_POLY),
        ("error_binaria",       "BVLS binaria",  COLOR_MONO),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bins = np.linspace(0, max(df_resumen["error_match_directo"].max(),
                              df_resumen["error_binaria"].max()), 31)
    for col, label, color in estrategias:
        media = df_resumen[col].mean()
        ax.hist(df_resumen[col], bins=bins, histtype="step", linewidth=2,
                color=color, label=f"{label} (μ={num(media,2)})")
        ax.axvline(media, color=color, linestyle=":", alpha=0.7, linewidth=1.2)

    ax.set_xlabel("Error euclídeo del perfil FAME")
    ax.set_ylabel("Número de soluciones del frente")
    ax.set_title("Fase 3 - Error de aproximación por estrategia (n = "
                 f"{len(df_resumen)})")
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_6_errores.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_6_errores.png")


def fig_5_7_n_componentes(df_libre):
    counts = df_libre["n_componentes"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(counts.index, counts.values, color=COLOR_SAT, alpha=0.8,
                  edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(val), ha="center", fontsize=10, fontweight="bold")

    ax.set_xlabel("Número de componentes activos en la mezcla (peso > 0,01)")
    ax.set_ylabel("Número de soluciones del frente")
    ax.set_title("Fase 3 - Complejidad de las mezclas (variante libre, n = "
                 f"{len(df_libre)})")
    ax.set_xticks(counts.index)
    ax.text(0.98, 0.95,
            f"Media: {num(df_libre['n_componentes'].mean())}\n"
            f"Mediana: {num(df_libre['n_componentes'].median(),0)}\n"
            f"Mínimo: {df_libre['n_componentes'].min()}\n"
            f"Máximo: {df_libre['n_componentes'].max()}",
            transform=ax.transAxes, fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.95,
                      edgecolor="gray"))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_7_n_componentes.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_7_n_componentes.png")


def fig_5_8_familias_mezclas(df_libre):
    apariciones, pesos = {}, {}
    for s in df_libre["componentes"]:
        for c in ast.literal_eval(s):
            f = c["familia"]
            apariciones[f] = apariciones.get(f, 0) + 1
            pesos[f]       = pesos.get(f, 0) + c["peso"]

    peso_total = sum(pesos.values())

    df_fam = pd.DataFrame({
        "Familia": list(apariciones.keys()),
        "Apariciones": list(apariciones.values()),
        "Peso_pct": [100 * pesos[f] / peso_total for f in apariciones.keys()],
    })

    top_apar = df_fam.sort_values("Apariciones", ascending=True).tail(15)
    top_peso = df_fam.sort_values("Peso_pct",    ascending=True).tail(15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    bars = axes[0].barh(top_apar["Familia"], top_apar["Apariciones"],
                        color=COLOR_SAT, alpha=0.85, edgecolor="black", linewidth=0.4)
    for bar, v in zip(bars, top_apar["Apariciones"]):
        axes[0].text(v + 1, bar.get_y() + bar.get_height()/2, str(v),
                     va="center", fontsize=9)
    axes[0].set_xlabel("Nº de apariciones como componente activo")
    axes[0].set_title("Apariciones como componente activo")

    bars = axes[1].barh(top_peso["Familia"], top_peso["Peso_pct"],
                        color=COLOR_POLY, alpha=0.85, edgecolor="black", linewidth=0.4)
    for bar, v in zip(bars, top_peso["Peso_pct"]):
        axes[1].text(v + 0.3, bar.get_y() + bar.get_height()/2, f"{num(v)}%",
                     va="center", fontsize=9)
    axes[1].set_xlabel("Porcentaje del peso total de las mezclas (%)")
    aplicar_coma_x(axes[0]); aplicar_coma_x(axes[1])
    axes[1].set_title("Contribución total al peso de las mezclas")

    plt.suptitle("Fase 3 - Familias más recurrentes en la formulación libre (top 15)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_8_familias_mezclas.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_8_familias_mezclas.png")


def _panel_caso(ax, row, fame_cols, label, color, idx):
    """Dibuja un panel de caso de estudio (objetivo vs mezcla) en el eje dado."""
    perfil_gen = np.array([row[f"{f}_gen"] for f in fame_cols])
    perfil_mez = np.array([row[f"{f}_mez"] for f in fame_cols])

    x = np.arange(len(fame_cols))
    width = 0.4
    ax.bar(x - width/2, perfil_gen, width, color=color, alpha=0.55,
           edgecolor="black", linewidth=0.4, label="Objetivo NSGA-II")
    ax.bar(x + width/2, perfil_mez, width, color=color, alpha=1.0,
           edgecolor="black", linewidth=0.4, label="Mezcla BVLS")
    ax.set_xticks(x)
    ax.set_xticklabels(fame_cols, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Composición (% en masa)", fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    aplicar_coma_y(ax)

    componentes = ast.literal_eval(row["componentes"])
    comp_str = "\n".join(
        f"  {num(c['peso'],2)}  {c['familia']} ({c['nombre']})"
        for c in sorted(componentes, key=lambda c: -c["peso"])
    )
    title = (f"{label} (sol. #{idx}) - componentes activos: {row['n_componentes']}\n"
             f"CN: {num(row['Cetane Number_gen'])}→{num(row['Cetane Number_mez'])}  |  "
             f"IV: {num(row['Indice Yodo [gI2/100g]_gen'])}→{num(row['Indice Yodo [gI2/100g]_mez'])}  |  "
             f"CFPP: {num(row['Cold filter plugging point [C]_gen'])}→"
             f"{num(row['Cold filter plugging point [C]_mez'])}  |  "
             f"Error: {num(row['error_mezcla'],2)}")
    ax.set_title(title, fontsize=11.5)
    ax.text(0.985, 0.97, comp_str, transform=ax.transAxes,
            fontsize=9, va="top", ha="right", family="monospace",
            bbox=dict(boxstyle="round", facecolor="white",
                      alpha=0.92, edgecolor="gray"))
    ax.legend(loc="upper left", fontsize=9.5)


def fig_5_9_casos_estudio(df_libre, fame_cols, df_pareto):
    """Genera las dos figuras de casos de estudio: 5.9a (máx CN, mín IV) y
    5.9b (mín CFPP, compromiso). Se parten en dos para mejorar la legibilidad."""
    casos = _calcular_extremos(df_pareto)
    items = list(casos.items())  # orden: máx CN, mín IV, mín CFPP, compromiso

    # --- Figura 5.9a: máximo CN y mínimo IV ---
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    for ax, (idx, (label, color)) in zip(axes, items[:2]):
        row = df_libre[df_libre["generado_id"] == idx].iloc[0]
        _panel_caso(ax, row, fame_cols, label, color, idx)
    plt.suptitle("Fase 3 - Casos de estudio (I): perfil objetivo vs mezcla real",
                 fontsize=13, y=1.005)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_9a_casos_estudio.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_9a_casos_estudio.png")

    # --- Figura 5.9b: mínimo CFPP y compromiso equilibrado ---
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    for ax, (idx, (label, color)) in zip(axes, items[2:]):
        row = df_libre[df_libre["generado_id"] == idx].iloc[0]
        _panel_caso(ax, row, fame_cols, label, color, idx)
    plt.suptitle("Fase 3 - Casos de estudio (II): perfil objetivo vs mezcla real",
                 fontsize=13, y=1.005)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_9b_casos_estudio.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_9b_casos_estudio.png")


# --- Fase 4: clustering ----------------------------------------------------

def fig_5_10_clusters_dbscan(df_vis):
    clusters_unique = sorted(df_vis["Cluster"].unique())
    n_clusters = len([c for c in clusters_unique if c != -1])
    cmap = plt.colormaps.get_cmap("tab10").resampled(max(n_clusters, 1))

    fig, ax = plt.subplots(figsize=(10, 7))

    mask_noise = df_vis["Cluster"] == -1
    ax.scatter(df_vis.loc[mask_noise, "PC1"], df_vis.loc[mask_noise, "PC2"],
               c="lightgray", s=18, alpha=0.5, edgecolor="none",
               label=f"Ruido (-1): {mask_noise.sum()}")

    for i, c in enumerate([c for c in clusters_unique if c != -1]):
        mask = df_vis["Cluster"] == c
        ax.scatter(df_vis.loc[mask, "PC1"], df_vis.loc[mask, "PC2"],
                   c=[cmap(i)], s=35, alpha=0.85,
                   edgecolor="black", linewidth=0.3,
                   label=f"Cluster {c}: {mask.sum()}")

    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Fase 4 - Clusters identificados por DBSCAN (PCA 2D)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=9, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_10_clusters_dbscan.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_10_clusters_dbscan.png")


def fig_5_11_familias_clusters(df_top):
    orden = sorted([c for c in df_top.index if c != -1])
    if -1 in df_top.index:
        orden = orden + [-1]
    df_top_ord = df_top.reindex(orden)
    df_top_ord.index = [f"C{c}" if c != -1 else "Ruido" for c in df_top_ord.index]

    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(df_top_ord, annot=True, fmt="d", cmap="YlOrRd",
                linewidths=0.5, cbar_kws={"label": "Nº muestras"},
                ax=ax, annot_kws={"size": 9})
    ax.set_xlabel("Familia biológica"); ax.set_ylabel("Cluster")
    ax.set_title("Fase 4 - Distribución cluster × familia (14 familias dominantes)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_11_familias_clusters.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_11_familias_clusters.png")


# --- Conexión Fase 2 <-> Fase 4 --------------------------------------------

def fig_5_12_pareto_clusters(df_pareto, fame_cols, df_vis, df_pca5):
    """Proyecta el frente de Pareto sobre los clusters de la base. Usa los
    modelos PCA guardados por clustering.py para garantizar el mismo espacio,
    y asigna cada solución al cluster de su vecino más cercano en PCA-5D.
    El reparto resultante se escribe también en pareto_clusters_meta.txt."""
    pca5 = joblib.load(PCA5_MODEL)
    pca2 = joblib.load(PCA2_MODEL)

    X_pareto   = df_pareto[fame_cols].values
    X_pareto_5 = pca5.transform(X_pareto)
    X_pareto_2 = pca2.transform(X_pareto_5)

    # Asignación de cluster por vecino más cercano en el espacio PCA-5D real
    cols_pc5 = [f"PC{i+1}" for i in range(5)]
    X_real_5 = df_pca5[cols_pc5].values
    clusters_real = df_pca5["Cluster"].values
    nn = NearestNeighbors(n_neighbors=1).fit(X_real_5)
    _, idx_nn = nn.kneighbors(X_pareto_5)
    clusters_pareto = clusters_real[idx_nn.flatten()]

    extremos = _calcular_extremos(df_pareto)

    fig, ax = plt.subplots(figsize=(11, 7.5))
    clusters_unique = sorted(df_vis["Cluster"].unique())
    n_clusters = len([c for c in clusters_unique if c != -1])
    cmap = plt.colormaps.get_cmap("tab10").resampled(max(n_clusters, 1))

    mask_noise = df_vis["Cluster"] == -1
    ax.scatter(df_vis.loc[mask_noise, "PC1"], df_vis.loc[mask_noise, "PC2"],
               c="lightgray", s=12, alpha=0.35, edgecolor="none")
    for i, c in enumerate([c for c in clusters_unique if c != -1]):
        mask = df_vis["Cluster"] == c
        ax.scatter(df_vis.loc[mask, "PC1"], df_vis.loc[mask, "PC2"],
                   c=[cmap(i)], s=30, alpha=0.45, edgecolor="none", label=f"C{c}")

    ax.scatter(X_pareto_2[:, 0], X_pareto_2[:, 1],
               c="black", s=18, alpha=0.7, marker="x", linewidth=1.0,
               label="Frente Pareto", zorder=4)
    for idx, (label, color) in extremos.items():
        ax.scatter([X_pareto_2[idx, 0]], [X_pareto_2[idx, 1]],
                   c=color, s=260, marker="*",
                   edgecolor="black", linewidth=1.2, label=label, zorder=10)

    ax.text(0.02, 0.98,
            "Las 'x' negras son las 300 soluciones óptimas (NSGA-II).\n"
            "Los colores de fondo son los clusters de la BBDD (DBSCAN).\n"
            "Las estrellas marcan las 4 soluciones representativas.",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="white",
                      alpha=0.95, edgecolor="gray"))

    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Conexión Fase 2 ↔ Fase 4 - Frente de Pareto sobre los clusters",
                 fontsize=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_5_12_pareto_clusters.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("  -> fig_5_12_pareto_clusters.png")

    # Reparto del frente por cluster: el resultado del 53,3 %, documentado
    reparto = pd.Series(clusters_pareto).value_counts().sort_index()
    total = len(clusters_pareto)
    meta_path = os.path.join("RESULTADOS", "pareto_clusters_meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("Asignación del frente de Pareto a clusters de la BBDD\n")
        f.write("Criterio: vecino más cercano en el espacio PCA-5D\n")
        f.write("=" * 55 + "\n\n")
        for c, n in reparto.items():
            label = "Ruido" if c == -1 else f"Cluster {c}"
            f.write(f"  {label:<12s}: {n:>3d} soluciones ({100*n/total:.1f}%)\n")
    print(f"\n  Reparto del frente por cluster -> {meta_path}")
    for c, n in reparto.items():
        label = "Ruido" if c == -1 else f"Cluster {c}"
        print(f"    {label:<12s}: {n:>3d} ({100*n/total:.1f}%)")


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_data    = pd.read_pickle(DATA_FILE)
    df_cv      = pd.read_excel(CV_FILE)
    df_pred    = pd.read_excel(PRED_FILE)
    df_pareto  = pd.read_excel(PARETO_FILE)
    df_hv      = pd.read_excel(HV_FILE)
    df_resumen = pd.read_excel(RESUMEN_FILE)
    df_libre   = pd.read_excel(LIBRE_FILE)
    df_vis     = pd.read_excel(PCA2D_FILE)
    df_pca5    = pd.read_excel(PCA5D_FILE)
    df_top_fam = pd.read_excel(TOP_FAM_FILE, index_col=0)

    fame_cols    = [c for c in df_data.columns if c.startswith("C") and ":" in c]
    familias_top = df_top_fam.columns.tolist()

    print("=" * 60)
    print("GENERANDO FIGURAS DEL CAPÍTULO 5")
    print("=" * 60)

    print("\nFase 1: modelos predictivos")
    fig_5_1_heatmap_modelos(df_cv)
    fig_5_2_scatter_pred_real(df_cv, df_pred)

    print("\nFase 2: NSGA-II")
    fig_5_3_convergencia_hv(df_hv)
    fig_5_4_pareto_2d(df_pareto)
    fig_5_5_pareto_2d(df_pareto)

    print("\nFase 3: mezclas")
    fig_5_6_errores(df_resumen)
    fig_5_7_n_componentes(df_libre)
    fig_5_8_familias_mezclas(df_libre)
    fig_5_9_casos_estudio(df_libre, fame_cols, df_pareto)

    print("\nFase 4: clustering")
    fig_5_10_clusters_dbscan(df_vis)
    fig_5_11_familias_clusters(df_top_fam)

    print("\nConexión Fases 2 <-> 4")
    fig_5_12_pareto_clusters(df_pareto, fame_cols, df_vis, df_pca5)

    print("\n" + "=" * 60)
    print(f"COMPLETADO. Figuras en {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()