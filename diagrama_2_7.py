# -*- coding: utf-8 -*-
"""
Diagrama del enfoque metodológico propuesto (apartado 2.7).
Flujo de trabajo unificado en cuatro fases.

Requisitos: matplotlib
Uso: python diagrama_2_7.py  (genera el PNG en la carpeta 'figuras')
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as patches

C = dict(bbdd="#E8E3EF", bbdd_e="#8B7DA8", proc="#CFE8F5", proc_e="#4A90C2",
         data="#E2EFC7", data_e="#7DA33F", ph="#FAFAFA", ph_e="#B5B5B5",
         cl="#FBE6D4", cl_e="#D08B4A", tx="#1A1A1A", ar="#404040")
FS = 10.5

fig, ax = plt.subplots(figsize=(11, 13.5))
ax.set_xlim(0, 11); ax.set_ylim(0, 15.5); ax.axis("off")

def cil(x, y, w, h, l):
    e = h*0.16
    ax.add_patch(patches.Rectangle((x-w/2, y-h/2+e/2), w, h-e, fc=C['bbdd'], ec=C['bbdd_e'], lw=1.7, zorder=2))
    ax.add_patch(patches.Ellipse((x, y-h/2+e/2), w, e, fc=C['bbdd'], ec=C['bbdd_e'], lw=1.7, zorder=1))
    ax.add_patch(patches.Ellipse((x, y+h/2-e/2), w, e, fc=C['bbdd'], ec=C['bbdd_e'], lw=1.7, zorder=3))
    ax.text(x, y, l, ha="center", va="center", fontsize=FS+1, color=C['tx'], fontweight="bold", zorder=4)

def proc(x, y, w, h, l, ec=None, fc=None):
    ec = ec or C['proc_e']; fc = fc or C['proc']
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.7, zorder=3))
    ax.text(x, y, l, ha="center", va="center", fontsize=FS, color=C['tx'], zorder=4)

def dato(x, y, w, h, l, ec=None, fc=None):
    ec = ec or C['data_e']; fc = fc or C['data']; sk = w*0.12
    pts = [(x-w/2+sk, y+h/2), (x+w/2+sk, y+h/2), (x+w/2-sk, y-h/2), (x-w/2-sk, y-h/2)]
    ax.add_patch(patches.Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.7, zorder=3))
    ax.text(x, y, l, ha="center", va="center", fontsize=FS-0.5, color=C['tx'], zorder=4)

def caja_fase(x0, y0, x1, y1, ec=None, fc=None):
    ec = ec or C['ph_e']; fc = fc or C['ph']
    ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0, boxstyle="round,pad=0.02",
                 fc=fc, ec=ec, lw=1.5, linestyle=(0, (5, 3)), zorder=0, alpha=0.6))

def etiqueta_fase(x, y, l, ha="right"):
    ax.text(x, y, l, ha=ha, va="bottom", fontsize=FS+1.5, color="#777777",
            fontweight="bold", style="italic", zorder=6)

def fl(p0, p1, rad=0.0, ls="-", lw=1.8, col=None):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=19, lw=lw,
                 color=col or C['ar'], zorder=5, linestyle=ls,
                 connectionstyle=f"arc3,rad={rad}"))

# ===== BBDD =====
cil(5.5, 14.4, 1.8, 1.35, "BBDD")

# ===== FASE 1 =====
caja_fase(2.2, 11.3, 9.0, 13.2)
etiqueta_fase(8.85, 13.32, "Fase 1")
proc(4.1, 12.2, 2.7, 1.2, "Aprendizaje\nautomático")
dato(7.4, 12.2, 2.4, 1.1, "Modelos\npredictivos")
fl((5.45, 12.2), (6.15, 12.2))

# ===== FASE 2 =====
caja_fase(2.2, 8.8, 9.0, 10.7)
etiqueta_fase(8.85, 10.82, "Fase 2")
proc(4.1, 9.75, 2.7, 1.2, "Optimización\nmultiobjetivo\n(NSGA-II)")
dato(7.4, 9.75, 2.4, 1.1, "Frente de\nPareto")
fl((5.45, 9.75), (6.15, 9.75))

# ===== FASE 3 =====
caja_fase(2.2, 6.3, 9.0, 8.2)
etiqueta_fase(8.85, 8.32, "Fase 3")
proc(4.1, 7.25, 2.7, 1.2, "Formulación\nde mezclas\n(BVLS)")
dato(7.4, 7.25, 2.4, 1.1, "Mezcla\nresultante")
fl((5.45, 7.25), (6.15, 7.25))

# ===== FASE 4 (transversal) — etiqueta a la IZQUIERDA para no cruzar la flecha =====
caja_fase(2.2, 3.2, 9.0, 5.1, ec=C['cl_e'], fc="#FDF3EA")
etiqueta_fase(2.4, 5.12, "Fase 4", ha="left")
ax.text(4.05, 3.42, "análisis transversal", ha="center", va="bottom",
        fontsize=FS-1, color=C['cl_e'], style="italic", zorder=1)
proc(4.1, 4.15, 2.7, 1.2, "PCA +\nagrupamiento\n(DBSCAN)", ec=C['cl_e'], fc=C['cl'])
dato(7.4, 4.15, 2.4, 1.1, "Estructura\nde clusters", ec=C['cl_e'], fc="#F5E0CC")
fl((5.45, 4.15), (6.15, 4.15))

# ===== NODO DE INTEGRACIÓN =====
proc(5.5, 1.5, 3.6, 1.05, "Interpretación conjunta\n(frente de Pareto\nsobre los clusters)",
     ec="#888888", fc="#EEEEEE")

# ===== FLUJO PRINCIPAL =====
fl((5.5, 13.72), (4.3, 12.85), rad=0.1)      # BBDD -> F1
fl((7.4, 11.62), (4.3, 10.4), rad=0.05)      # modelos -> F2
fl((7.4, 9.15), (4.3, 7.9), rad=0.05)        # pareto -> F3

# ===== RAMA LATERAL A FASE 4 =====
fl((4.6, 14.15), (1.3, 13.2), rad=0.35)      # BBDD -> lateral
fl((1.3, 13.2), (1.3, 4.15))                 # baja por el lateral
fl((1.3, 4.15), (2.45, 4.15))                # entra a F4

# ===== INTEGRACIÓN =====
fl((7.9, 9.2), (6.4, 2.0), rad=-0.42, ls=(0, (5, 2)), lw=1.5)  # pareto -> integración (punteada)
fl((7.4, 3.6), (6.0, 1.95), rad=-0.12)                        # clusters -> integración

# ===== LEYENDA =====
handles = [mpatches.Patch(fc=C['proc'], ec=C['proc_e'], label="Proceso algorítmico"),
           mpatches.Patch(fc=C['data'], ec=C['data_e'], label="Datos (entrada / salida)"),
           mpatches.Patch(fc=C['bbdd'], ec=C['bbdd_e'], label="Base de datos"),
           mpatches.Patch(fc=C['cl'], ec=C['cl_e'], label="Análisis transversal")]
ax.legend(handles=handles, loc="lower left", fontsize=FS-1, framealpha=0.95, bbox_to_anchor=(0.0, 0.0))

plt.title("Enfoque metodológico propuesto:\nflujo de trabajo unificado en cuatro fases",
          fontsize=FS+3, fontweight="bold", pad=10)
plt.tight_layout()

os.makedirs("figuras", exist_ok=True)
plt.savefig(os.path.join("figuras", "fig_2_7_enfoque_metodologico.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Diagrama generado en figuras/fig_2_7_enfoque_metodologico.png")