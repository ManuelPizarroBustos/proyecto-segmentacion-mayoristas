# Perfiles de Clientes Mayoristas — Logística y Distribución (Caso 4)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-K--Means%20%7C%20PCA-orange)
![Metodología](https://img.shields.io/badge/Metodología-CRISP--DM-teal)
![Estado](https://img.shields.io/badge/Estado-Completado%20(99.2%25)-brightgreen)

Proyecto de Ciencia de Datos y Gestión de Proyectos desarrollado bajo el marco metodológico **CRISP-DM** para la asignatura **Gestión de Proyectos de Datos (SCY1102)** — **Duoc UC**.

El objetivo es segmentar la cartera histórica de clientes mayoristas (*Wholesale Customers*, $N = 440$) según su gasto anual en seis categorías de productos para orientar decisiones operativas de **flota logística, gestión de inventario y promociones comerciales**.

---

## Estructura del Repositorio

```text
proyecto-segmentacion-mayoristas/
├── data/
│   ├── Wholesale customers data.csv              # Dataset original UCI (440 registros × 8 variables)
│   └── clientes_segmentados.csv                # Entregable final con etiquetas de perfil y proporciones
├── docs/
│   ├── CartaGantt_Alineada_CRISPDM_Grupo6.pdf  # Cronograma maestro alineado a las 6 fases CRISP-DM
│   ├── EDT_Grupo6_EV3.pdf                      # Estructura de Desglose del Trabajo (línea base)
│   ├── MatrizRiesgosGrupo6_EV3.pdf             # Matriz inicial de riesgos y planes de mitigación
│   └── RoadmapGrupo6_EV3.pdf                   # Hoja de ruta metodológica del proyecto
├── images/
│   ├── fig1_evaluacion_k.png                   # Curvas Método del Codo (WCSS) y Coeficiente de Silueta
│   ├── fig2_perfiles_consumo.png               # Gasto promedio anual por categoría según segmento
│   └── fig3_pca_clusters.png                   # Proyección espacial PCA 2D (71,3 % varianza explicada)
├── notebook/
│   └── Pipeline.ipynb                          # Pipeline reproducible de auditoría, ETL, K-Means y PCA
├── src/
│   └── INFORME DE IMPLEMENTACION.docx          # Informe ejecutivo de implementación, monitoreo y control
└── README.md                                   # Documentación principal del proyecto
Resumen Técnico y Resultados (CRISP-DM)
1. Calidad de Datos y Preprocesamiento
Auditoría estructural: 440 registros × 8 variables (int64), con 0 valores nulos y 0 duplicados exactos.

Ingeniería de características: Creación de la métrica consolidada Gasto_Total (media: 33.226,1 u.m.; mediana: 27.492,0 u.m.) y proporciones porcentuales por categoría.

Mitigación de asimetría (Outliers): Para conservar cuentas clave de alto volumen sin distorsionar las distancias euclidianas, se aplicó transformación logarítmica (np.log1p) seguida de estandarización (StandardScaler), reduciendo la asimetría (skewness) de Delicassen de 11,15 a -1,09.

2. Selección del Modelo y Segmentos Identificados
Tras evaluar $k \in [2, 8]$, se seleccionó K-Means ($k = 3$) (random_state=42, n_init=20), alcanzando el Índice de Davies-Bouldin más bajo del experimento (1,3482) y un Coeficiente de Silueta de 0,2583 antes de la caída de cohesión observada en $k = 4$ (0,1885).
ClústerPerfil ComercialClientes (%)Gasto Medio AnualCategorías DominantesAcción Logística y Comercial SugeridaC0Cuentas Clave Integrales145 (33,0 %)53.273,4 u.m.Fresh, Grocery, MilkFlota mixta prioritaria, ejecutivos dedicados y stock de seguridad total.C1Horeca Frescos y Congelados212 (48,2 %)21.081,2 u.m.Fresh, FrozenRutas cortas de alta frecuencia con cadena de frío continua (98,6 % Canal 1).C2Minoristas Abarrotes y Limpieza83 (18,9 %)29.224,6 u.m.Grocery, Milk, Detergents_PaperDespachos consolidados de carga seca y promociones cruzadas por volumen.

3. Visualizaciones del Modelo
Gestión, Monitoreo y Control
Tablero Kanban de Seguimiento: [PEGAR AQUÍ EL ENLACE A TU TABLERO KANBAN]

Cumplimiento del Plan: 99,2 % de avance ponderado al corte del 26 de noviembre de 2026 (74 h ejecutadas frente a 75 h planificadas; -1,3 % de variación).

Auditoría Ética y Normativa: Validación cruzada por canal y región (RNF-03) confirmando que los segmentos minoritarios no fueron absorbidos por el canal mayoritario, y resguardo de datos conforme a la Ley N.º 21.719 (Chile).

Reproducibilidad y Ejecución Local
Clonar el repositorio:

git clone [https://github.com/TU-USUARIO/proyecto-segmentacion-mayoristas.git](https://github.com/TU-USUARIO/proyecto-segmentacion-mayoristas.git)
cd proyecto-segmentacion-mayoristas

Instalar dependencias:

pip install pandas numpy matplotlib seaborn scikit-learn jupyter

Ejecutar el pipeline:
Abre y ejecuta todas las celdas de notebook/Pipeline.ipynb. El script lee automáticamente desde ../data/Wholesale customers data.csv, regenera las métricas y exporta ../data/clientes_segmentados.csv.

Créditos y Fuente de Datos
Autor: Manuel Pizarro Bustos — Grupo 6 (Ingeniería en Informática con mención en Ciencia de Datos, Duoc UC).

Docente: Jorge Moscoso Santander.

Dataset: Cardoso, M. (2013). Wholesale customers [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5030X