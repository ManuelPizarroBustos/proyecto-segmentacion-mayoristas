# Perfiles de Clientes Mayoristas — Caso 4: Logística y Distribución

Proyecto de Ciencia de Datos desarrollado bajo el marco metodológico **CRISP-DM** para la asignatura **Gestión de Proyectos de Datos (SCY1102)** — Duoc UC.

## Estructura del Repositorio
* `data/`: Dataset original (`Wholesale customers data.csv`) y entregable procesado con etiquetas de clúster (`clientes_segmentados.csv`).
* `notebook/`: Pipeline reproducible en Python (`pipeline_segmentacion.ipynb`) y visualizaciones analíticas (`fig1`, `fig2`, `fig3`).

## Resultados Principales
* **Preprocesamiento:** Auditoría de calidad (440 registros × 8 variables, 0 nulos, 0 duplicados), transformación logarítmica (`log1p`) y estandarización (`StandardScaler`).
* **Modelado:** Clustering **K-Means ($k = 3$)** con Índice Davies-Bouldin de `1,3482` y Coeficiente de Silueta de `0,2583`.
* **Perfiles identificados:** C0 Cuentas Clave Integrales ($n=145$), C1 Horeca Frescos y Congelados ($n=212$) y C2 Minoristas Abarrotes y Limpieza ($n=83$).