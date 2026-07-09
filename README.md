================================================================
TRABAJO FIN DE GRADO
Optimización de la composición de FAME de un biodiésel mediante técnicas de inteligencia artificial
================================================================

ESTRUCTURA DEL REPOSITORIO
--------------------------

.
├── BBDD_TFG.xlsx                     Base de datos original
├── excel_a_dataset.py                Preparación de datos
├── train_ml.py                       Validación cruzada de modelos
├── train_ml_generar_modelos.py       Reentrenamiento de modelos finales
├── genetico.py                       Optimización multiobjetivo (NSGA-II)
├── prueba_composicional.py           Formulación de mezclas
├── clustering.py                     PCA y clustering
├── diagrama_2_7.py                   Generación del diagrama metodológico
├── graficos_3_2_eda.py               Figuras del Capítulo 3
├── graficos_3_3_preparacion.py       Figuras del Capítulo 3
├── graficos_5_resultados.py          Figuras del Capítulo 5
├── DATOS/
├── MODELOS/
├── RESULTADOS/
└── figuras/

REQUISITOS
----------

Python 3.12 o superior.

Las dependencias necesarias se encuentran recogidas en el archivo
requirements.txt.

Pueden instalarse mediante:

    pip install -r requirements.txt

ORDEN RECOMENDADO DE EJECUCIÓN
------------------------------

1) PREPARACIÓN DE LOS DATOS

    python excel_a_dataset.py

Lee la base de datos BBDD_TFG.xlsx, realiza el preprocesado descrito en la
memoria y genera:

    DATOS/DATOS_para_modelos_predictivos_filtro10.pkl

2) ENTRENAMIENTO Y VALIDACIÓN DE MODELOS (FASE 1)

    python train_ml.py

Evalúa los modelos predictivos mediante validación cruzada anidada y genera
los resultados utilizados para su comparación.

3) GENERACIÓN DE LOS MODELOS FINALES (FASE 1)

    python train_ml_generar_modelos.py

Selecciona el mejor modelo para cada propiedad y genera:

    MODELOS/modelos_genetico_filtro10.pkl
    MODELOS/modelos_seleccionados_meta.txt

4) OPTIMIZACIÓN MULTIOBJETIVO (FASE 2)

    python genetico.py

Ejecuta el algoritmo NSGA-II utilizando los modelos entrenados y almacena los
resultados en la carpeta RESULTADOS.

5) FORMULACIÓN DE MEZCLAS (FASE 3)

    python prueba_composicional.py

Obtiene las mezclas de biodiéseles reales que mejor aproximan las soluciones
del frente de Pareto y almacena los resultados correspondientes en RESULTADOS.

6) CARACTERIZACIÓN MEDIANTE CLUSTERING (FASE 4)

    python clustering.py

Realiza el análisis mediante PCA y DBSCAN y genera los archivos de resultados
empleados en el Capítulo 5.

GENERACIÓN DE FIGURAS
---------------------

Los scripts

    graficos_3_2_eda.py
    graficos_3_3_preparacion.py
    graficos_5_resultados.py
    diagrama_2_7.py

generan las figuras incluidas en la memoria, almacenándolas en la carpeta
figuras/.

REPRODUCIBILIDAD
----------------

Todos los procesos estocásticos emplean una semilla fija (seed = 1234), por lo
que ejecuciones sucesivas sobre los mismos datos producen resultados
reproducibles.

RESULTADOS
----------

Los principales archivos generados durante la ejecución del proyecto se
almacenan en las carpetas DATOS/, MODELOS/ y RESULTADOS/. Estos resultados
constituyen la base de las tablas, figuras y análisis presentados en la
memoria.