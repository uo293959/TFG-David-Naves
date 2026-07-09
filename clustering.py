"""
Fase 4: caracterización de la base de datos mediante clustering no supervisado.

Procedimiento:
  1) Reducción de dimensionalidad: PCA a 5 componentes sobre los 20 FAMEs.
  2) Clustering: DBSCAN(eps=6, min_samples=10) sobre el espacio PCA-5D.
  3) Análisis cruzado cluster-familia, filtrando familias con menos de 10
     muestras en la interpretación (pero conservándolas en el clustering).
  4) Segunda PCA a 2 componentes sobre el espacio PCA-5D, para visualización.

Este script solo produce los datos del clustering. Los gráficos finales se
generan en graficos_5_resultados.py, para mantener separados el cálculo y la
visualización.

Entrada:
  DATOS/DATOS_para_modelos_predictivos_filtro10.pkl

Salidas:
  RESULTADOS/clusters_DBSCAN_completo.xlsx
      -> dataset completo + columna 'Cluster'.
  RESULTADOS/clusters_PCA_5D.xlsx
      -> coordenadas PC1..PC5 + Cluster + Familia + Nombre. Es el espacio
         donde DBSCAN ha agrupado; sirve para asignar las soluciones del
         frente de Pareto a un cluster.
  RESULTADOS/clusters_PCA_2D.xlsx
      -> coordenadas PC1/PC2 + Cluster + Familia, para la visualización 2D.
  RESULTADOS/clusters_familias.xlsx
      -> tabla cruzada cluster x familia (todas las familias).
  RESULTADOS/clusters_familias_top.xlsx
      -> tabla cruzada cluster x familia restringida a familias con >= 10
         muestras (interpretación, apartado 4.6.3 de la memoria).
  RESULTADOS/pca5_model.joblib
      -> PCA-5D entrenado, para proyectar nuevas muestras (p. ej. soluciones
         del frente) al mismo espacio.
  RESULTADOS/pca2_model.joblib
      -> PCA-2D entrenado sobre el espacio PCA-5D, para visualización.
  RESULTADOS/clustering_meta.txt
      -> varianza explicada, tamaño de cada cluster y resumen para la memoria.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA


# --- Configuración ---------------------------------------------------------

INPUT_FILE = "DATOS/DATOS_para_modelos_predictivos_filtro10.pkl"
OUT_DIR    = "RESULTADOS"

N_PCA_CLUSTER  = 5     # componentes principales que entran a DBSCAN
N_PCA_VIS      = 2     # componentes principales solo para visualización
EPS            = 6
MIN_SAMPLES    = 10
UMBRAL_FAMILIA = 10    # muestras mínimas para conservar una familia en el
                       # análisis cruzado interpretativo
SEED           = 1234  # PCA y DBSCAN son deterministas; se fija por si acaso


# --- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_pickle(INPUT_FILE)
    fame_cols = [c for c in df.columns if c.startswith("C") and ":" in c]
    X = df[fame_cols].values

    print(f"Dataset: {df.shape}")

    # 1) PCA a 5 componentes, que serán la entrada de DBSCAN
    pca5 = PCA(n_components=N_PCA_CLUSTER, random_state=SEED)
    X_pca5 = pca5.fit_transform(X)
    var_explicada_5 = float(np.sum(pca5.explained_variance_ratio_))
    print(f"PCA({N_PCA_CLUSTER}) varianza explicada total: "
          f"{var_explicada_5:.4f} ({var_explicada_5 * 100:.2f}%)")
    print(f"Varianza por componente: {pca5.explained_variance_ratio_.round(4)}")

    # 2) DBSCAN sobre el espacio PCA-5D
    dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES)
    clusters = dbscan.fit_predict(X_pca5)
    df["Cluster"] = clusters

    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
    n_ruido    = int((clusters == -1).sum())
    print(f"\nDBSCAN(eps={EPS}, min_samples={MIN_SAMPLES})")
    print(f"  Clusters identificados: {n_clusters}")
    print(f"  Muestras ruido (-1):    {n_ruido} de {len(df)}")

    # 3) Análisis cruzado cluster-familia
    cluster_family = (df.groupby(["Cluster", "Familia"])
                        .size()
                        .unstack(fill_value=0))

    # Tabla completa con todas las familias
    cluster_family.to_excel(os.path.join(OUT_DIR, "clusters_familias.xlsx"))

    # Versión restringida a familias representadas (apartado 4.6.3)
    familias_counts = df["Familia"].value_counts()
    familias_top    = familias_counts[familias_counts >= UMBRAL_FAMILIA].index
    cluster_family_top = cluster_family[
        [f for f in familias_top if f in cluster_family.columns]
    ]
    cluster_family_top.to_excel(
        os.path.join(OUT_DIR, "clusters_familias_top.xlsx")
    )

    # Nº de familias reales, excluyendo muestras sin familia asignada
    # (valores nulos o vacíos), que no constituyen una familia biológica.
    familia_norm = df["Familia"].astype(str).str.strip()
    familia_valida = familia_norm[~familia_norm.isin(["", "nan", "None"])]
    n_familias = familia_valida.nunique()


    print(f"\nFamilias totales: {n_familias}")
    print(f"Familias con >= {UMBRAL_FAMILIA} muestras: {len(familias_top)}")
    print(f"Las {len(familias_top)} familias dominantes:")
    for fam, n in familias_counts[familias_counts >= UMBRAL_FAMILIA].items():
        print(f"  {fam:<20s} {n}")

    # 4) PCA a 2 componentes sobre el espacio PCA-5D, para visualizar
    pca2 = PCA(n_components=N_PCA_VIS, random_state=SEED)
    X_2d = pca2.fit_transform(X_pca5)

    df_vis = pd.DataFrame(X_2d, columns=["PC1", "PC2"])
    df_vis["Cluster"] = clusters
    df_vis["Familia"] = df["Familia"].values
    df_vis["Nombre"]  = df["Nombre"].values
    df_vis.to_excel(os.path.join(OUT_DIR, "clusters_PCA_2D.xlsx"), index=False)

    # Coordenadas PCA-5D con su cluster: es el espacio real donde se agrupó,
    # y el que se usa para asignar las soluciones del frente a un cluster.
    df_pca5 = pd.DataFrame(
        X_pca5,
        columns=[f"PC{i+1}" for i in range(N_PCA_CLUSTER)]
    )
    df_pca5["Cluster"] = clusters
    df_pca5["Familia"] = df["Familia"].values
    df_pca5["Nombre"]  = df["Nombre"].values
    df_pca5.to_excel(os.path.join(OUT_DIR, "clusters_PCA_5D.xlsx"), index=False)

    # Dataset completo con la asignación de cluster
    df.to_excel(os.path.join(OUT_DIR, "clusters_DBSCAN_completo.xlsx"),
                index=False)

    # Modelos PCA entrenados, para proyectar nuevas muestras al mismo espacio
    joblib.dump(pca5, os.path.join(OUT_DIR, "pca5_model.joblib"))
    joblib.dump(pca2, os.path.join(OUT_DIR, "pca2_model.joblib"))
    print(f"\nModelos PCA guardados en: {OUT_DIR}/pca5_model.joblib y pca2_model.joblib")

    # Metadatos para la memoria
    meta_path = os.path.join(OUT_DIR, "clustering_meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"Semilla aleatoria (random_state): {SEED}\n\n")
        f.write(f"PCA a {N_PCA_CLUSTER} componentes:\n")
        f.write(f"  Varianza explicada total: {var_explicada_5:.4f} "
                f"({var_explicada_5 * 100:.2f}%)\n")
        f.write(f"  Varianza por componente: "
                f"{pca5.explained_variance_ratio_.round(4).tolist()}\n\n")
        f.write(f"DBSCAN(eps={EPS}, min_samples={MIN_SAMPLES}):\n")
        f.write(f"  Clusters identificados: {n_clusters}\n")
        f.write(f"  Muestras ruido (-1):    {n_ruido} de {len(df)}\n")
        f.write(f"  Distribución de muestras por cluster:\n")
        for c, n in pd.Series(clusters).value_counts().sort_index().items():
            f.write(f"    Cluster {c:>3}: {n} muestras\n")
        f.write(f"\nFamilias totales en BBDD: {n_familias}\n")
        f.write(f"Familias con >= {UMBRAL_FAMILIA} muestras: {len(familias_top)}\n")

    print(f"\nMetadatos guardados en: {meta_path}")
    print(f"Resultados completos en: {OUT_DIR}/")


if __name__ == "__main__":
    main()