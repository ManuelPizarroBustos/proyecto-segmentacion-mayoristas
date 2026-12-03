# ==============================================================================
# APLICACIÓN OPERATIVA: Sistema Comercial de Segmentación y Despacho Mayorista
# ASIGNATURA: Gestión de Proyectos de Datos (SCY1102) - Evaluación Final (EFT)
# EJECUCIÓN: streamlit run app_segmentacion.py
# ==============================================================================

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Configuración de página corporativa
st.set_page_config(
    page_title="LogiSegment AI | Inteligencia Comercial y Logística",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para apariencia ejecutiva limpia
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1B365D 0%, #2B5B84 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.92rem;
        opacity: 0.9;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border-left: 4px solid #1B365D;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .playbook-box {
        background-color: #EEF6FF;
        border: 1px solid #B6D4FE;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-top: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

SPEND_COLS = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
ETIQUETAS_ES = {
    'Fresh': 'Frescos (Hortifrutícola/Carnes)',
    'Milk': 'Lácteos y Derivados',
    'Grocery': 'Abarrotes y Secos',
    'Frozen': 'Congelados',
    'Detergents_Paper': 'Detergentes y Papelería',
    'Delicassen': 'Delicatessen / Fiambrería'
}

PLAYBOOK_PERFILES = {
    0: {
        'nombre': 'C0: Cuentas Clave Integrales',
        'flota': 'Flota Mixta (Refrigerada + Carga Seca)',
        'frecuencia': 'Despacho Prioritario 48h / Ejecutivo Dedicado',
        'estrategia': 'Contratos anuales con descuento escalonado por volumen y reposición automática VMI.',
        'color': '#2E86C1'
    },
    1: {
        'nombre': 'C1: Horeca Frescos y Congelados',
        'flota': 'Cadena de Frío Especializada (0°C a -18°C)',
        'frecuencia': 'Entregas Fraccionadas 3x Semana (Ventana AM)',
        'estrategia': 'Packs gastronómicos perecibles, control estricto de merma y atención matinal prioritaria.',
        'color': '#28B463'
    },
    2: {
        'nombre': 'C2: Minoristas Abarrotes y Limpieza',
        'flota': 'Carga Seca / Paletizado Estándar',
        'frecuencia': 'Reposición Quincenal Consolidada',
        'estrategia': 'Combos de alta rotación (abarrotes + higiene), línea de crédito 30 días y ruteo zonal.',
        'color': '#E67E22'
    }
}

@st.cache_resource
def cargar_o_entrenar_sistema():
    """Carga el modelo serializado o entrena automáticamente si no existe aún."""
    rutas_csv = [
        '../data/Wholesale customers data.csv',
        'data/Wholesale customers data.csv',
        'Wholesale customers data.csv'
    ]
    df_raw = None
    for r in rutas_csv:
        if os.path.exists(r):
            df_raw = pd.read_csv(r)
            break
    if df_raw is None:
        url_uci = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"
        df_raw = pd.read_csv(url_uci)

    if 'ID_Cliente' not in df_raw.columns:
        df_raw.insert(0, 'ID_Cliente', [f"CLI-{i+1:04d}" for i in range(len(df_raw))])

    df_raw['Gasto_Total'] = df_raw[SPEND_COLS].sum(axis=1)
    for col in SPEND_COLS:
        df_raw[f'Pct_{col}'] = (df_raw[col] / df_raw['Gasto_Total'] * 100).round(2)

    X_log = np.log1p(df_raw[SPEND_COLS])

    if os.path.exists('modelo_segmentacion_mayorista.joblib'):
        artefacto = joblib.load('modelo_segmentacion_mayorista.joblib')
        scaler = artefacto['scaler']
        kmeans = artefacto['kmeans']
        pca = artefacto['pca']
        X_scaled = scaler.transform(X_log)
    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_log)
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
        kmeans.fit(X_scaled)
        pca = PCA(n_components=2, random_state=42)
        pca.fit(X_scaled)
        artefacto = {
            'version_modelo': '1.0.0-EFT',
            'fecha_entrenamiento': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'random_state': 42,
            'spend_cols': SPEND_COLS,
            'scaler': scaler,
            'kmeans': kmeans,
            'pca': pca,
            'playbook': PLAYBOOK_PERFILES,
            'baseline_drift': {
                'log_means': X_log.mean().to_dict(),
                'log_stds': X_log.std().to_dict(),
                'cluster_shares': (pd.Series(kmeans.predict(X_scaled)).value_counts(normalize=True) * 100).round(2).to_dict(),
                'n_entrenamiento': int(len(df_raw))
            }
        }
        joblib.dump(artefacto, 'modelo_segmentacion_mayorista.joblib')

    df_raw['Cluster'] = kmeans.predict(X_scaled)
    coords = pca.transform(X_scaled)
    df_raw['PCA1'], df_raw['PCA2'] = coords[:, 0], coords[:, 1]
    df_raw['Perfil_Cliente'] = df_raw['Cluster'].map(lambda c: PLAYBOOK_PERFILES[c]['nombre'])
    df_raw['Tipo_Flota_Asignada'] = df_raw['Cluster'].map(lambda c: PLAYBOOK_PERFILES[c]['flota'])
    df_raw['Frecuencia_Despacho'] = df_raw['Cluster'].map(lambda c: PLAYBOOK_PERFILES[c]['frecuencia'])
    df_raw['Accion_Comercial'] = df_raw['Cluster'].map(lambda c: PLAYBOOK_PERFILES[c]['estrategia'])
    df_raw['Canal_Nombre'] = df_raw['Channel'].map({1: 'Horeca (Hoteles/Restaurantes)', 2: 'Retail (Minorista)'})
    df_raw['Region_Nombre'] = df_raw['Region'].map({1: 'Zona Norte / Lisboa', 2: 'Zona Centro / Oporto', 3: 'Zona Sur / Otras'})

    sil = round(silhouette_score(X_scaled, df_raw['Cluster']), 4)
    db = round(davies_bouldin_score(X_scaled, df_raw['Cluster']), 4)
    return df_raw, artefacto, sil, db

df, artefacto, sil_score, db_score = cargar_o_entrenar_sistema()

# Encabezado ejecutivo
st.markdown("""
<div class="main-header">
    <h1>🚚 LogiSegment AI — Plataforma de Inteligencia Comercial y Despacho Mayorista</h1>
    <p>Motor de Segmentación K-Means (k = 3) | Asignación Dinámica de Flota, Cotizador Predictivo y Monitoreo de Data Drift</p>
</div>
""", unsafe_allow_html=True)

# Barra lateral de filtros globales
with st.sidebar:
    st.header("🎛️ Filtros Operativos")
    perfiles_sel = st.multiselect(
        "Perfil de Cliente:",
        options=sorted(df['Perfil_Cliente'].unique()),
        default=sorted(df['Perfil_Cliente'].unique())
    )
    canales_sel = st.multiselect(
        "Canal Comercial:",
        options=sorted(df['Canal_Nombre'].unique()),
        default=sorted(df['Canal_Nombre'].unique())
    )
    regiones_sel = st.multiselect(
        "Zona Geográfica:",
        options=sorted(df['Region_Nombre'].unique()),
        default=sorted(df['Region_Nombre'].unique())
    )
    st.markdown("---")
    st.subheader("⚙️ Estado del Servicio ML")
    st.success(f"Modelo Activo: `v{artefacto.get('version_modelo', '1.0.0-EFT')}`")
    st.caption(f"• Algoritmo: K-Means (k=3, seed=42)\n• Coef. Silueta: `{sil_score}`\n• Davies-Bouldin: `{db_score}`\n• Cumplimiento: Ley N.º 21.719")

df_filt = df[
    (df['Perfil_Cliente'].isin(perfiles_sel)) &
    (df['Canal_Nombre'].isin(canales_sel)) &
    (df['Region_Nombre'].isin(regiones_sel))
]

# Pestañas principales del sistema
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Dashboard Ejecutivo y Logístico",
    "🤖 2. Clasificador Predictivo de Nuevos Clientes",
    "📦 3. Generador de Órdenes ERP / WMS",
    "🛡️ 4. Monitoreo de Data Drift y Auditoría Ética"
])

# ==============================================================================
# TAB 1: DASHBOARD EJECUTIVO Y LOGÍSTICO
# ==============================================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    total_clientes = len(df_filt)
    facturacion_total = df_filt['Gasto_Total'].sum()
    ticket_promedio = df_filt['Gasto_Total'].mean() if total_clientes > 0 else 0
    pct_frio = (df_filt['Cluster'].isin([0, 1]).mean() * 100) if total_clientes > 0 else 0

    c1.metric("Cartera Activa Filtrada", f"{total_clientes} clientes", f"{total_clientes/len(df)*100:.1f}% del total")
    c2.metric("Volumen Anual Gestionado", f"{facturacion_total:,.0f} u.m.", "Facturación consolidada")
    c3.metric("Ticket Promedio Anual", f"{ticket_promedio:,.0f} u.m.", "Por cuenta mayorista")
    c4.metric("Demanda Cadena de Frío", f"{pct_frio:.1f}%", "Perfiles C0 + C1")

    st.markdown("---")
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("Mix de Compra Promedio por Segmento (u.m.)")
        if total_clientes > 0:
            resumen_cat = df_filt.groupby('Perfil_Cliente')[SPEND_COLS].mean().reset_index()
            resumen_melt = resumen_cat.melt(id_vars='Perfil_Cliente', var_name='Categoría', value_name='Gasto Promedio')
            fig_bar = px.bar(
                resumen_melt, x='Perfil_Cliente', y='Gasto Promedio', color='Categoría',
                barmode='group', text_auto='.0f',
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_bar.update_layout(height=400, xaxis_title="", yaxis_title="Gasto Promedio (u.m.)", legend_title="Categoría")
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("Seleccione al menos un filtro en el panel izquierdo.")

    with col_right:
        st.subheader("Mapa de Separación de Clústeres (PCA 2D)")
        if total_clientes > 0:
            var_exp = artefacto['pca'].explained_variance_ratio_ * 100
            fig_pca = px.scatter(
                df_filt, x='PCA1', y='PCA2', color='Perfil_Cliente',
                hover_data=['ID_Cliente', 'Gasto_Total', 'Tipo_Flota_Asignada'],
                color_discrete_map={
                    'C0: Cuentas Clave Integrales': '#2E86C1',
                    'C1: Horeca Frescos y Congelados': '#28B463',
                    'C2: Minoristas Abarrotes y Limpieza': '#E67E22'
                }
            )
            fig_pca.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=0.8, color='white')))
            fig_pca.update_layout(
                height=400,
                xaxis_title=f"Componente Principal 1 ({var_exp[0]:.1f}% var.)",
                yaxis_title=f"Componente Principal 2 ({var_exp[1]:.1f}% var.)",
                legend_title="Segmento"
            )
            st.plotly_chart(fig_pca, use_container_width=True)

    st.subheader("📋 Matriz Operativa de Decisiones Comerciales y Logísticas")
    tabla_ops = pd.DataFrame([
        {
            "Perfil Identificado": PLAYBOOK_PERFILES[k]['nombre'],
            "Clientes (n)": int((df_filt['Cluster'] == k).sum()),
            "Ticket Promedio (u.m.)": f"{df_filt.loc[df_filt['Cluster'] == k, 'Gasto_Total'].mean():,.0f}" if (df_filt['Cluster'] == k).sum() > 0 else "0",
            "Flota Asignada": PLAYBOOK_PERFILES[k]['flota'],
            "Frecuencia Despacho": PLAYBOOK_PERFILES[k]['frecuencia'],
            "Playbook Comercial": PLAYBOOK_PERFILES[k]['estrategia']
        }
        for k in [0, 1, 2]
    ])
    st.dataframe(tabla_ops, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: CLASIFICADOR PREDICTIVO DE NUEVOS CLIENTES (MODELO COMO SERVICIO)
# ==============================================================================
with tab2:
    st.subheader("🤖 Simulador de Alta y Clasificación Automática de Clientes Nuevos")
    st.write("Ingrese la proyección o historial anual de compras del cliente en las 6 categorías. El motor aplicará `log1p + StandardScaler + K-Means` en tiempo real para asignar su segmento y protocolo logístico.")

    with st.form("form_nuevo_cliente"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            in_fresh = st.number_input("Fresh — Frescos (u.m./año)", min_value=0, max_value=200000, value=14500, step=500)
            in_milk = st.number_input("Milk — Lácteos (u.m./año)", min_value=0, max_value=200000, value=3200, step=250)
        with col_b:
            in_grocery = st.number_input("Grocery — Abarrotes (u.m./año)", min_value=0, max_value=200000, value=4100, step=250)
            in_frozen = st.number_input("Frozen — Congelados (u.m./año)", min_value=0, max_value=200000, value=3800, step=250)
        with col_c:
            in_detergents = st.number_input("Detergents_Paper — Limpieza (u.m./año)", min_value=0, max_value=200000, value=650, step=100)
            in_deli = st.number_input("Delicassen — Delicatessen (u.m./año)", min_value=0, max_value=200000, value=1200, step=100)

        submitted = st.form_submit_button("⚡ Clasificar Cliente y Generar Playbook Operativo", use_container_width=True)

    if submitted:
        nuevo_df = pd.DataFrame([{
            'Fresh': in_fresh, 'Milk': in_milk, 'Grocery': in_grocery,
            'Frozen': in_frozen, 'Detergents_Paper': in_detergents, 'Delicassen': in_deli
        }])
        nuevo_log = np.log1p(nuevo_df[SPEND_COLS])
        nuevo_scaled = artefacto['scaler'].transform(nuevo_log)
        cluster_pred = int(artefacto['kmeans'].predict(nuevo_scaled)[0])
        pca_pred = artefacto['pca'].transform(nuevo_scaled)[0]

        # Cálculo de confianza relativa (inverso de distancia a centroides)
        dists = np.linalg.norm(artefacto['kmeans'].cluster_centers_ - nuevo_scaled, axis=1)
        inv_dists = 1.0 / (dists + 1e-6)
        afinidades = (inv_dists / inv_dists.sum() * 100).round(1)

        info_p = PLAYBOOK_PERFILES[cluster_pred]
        gasto_nuevo = nuevo_df.sum(axis=1).values[0]

        st.success(f"### ✅ Segmento Asignado: **{info_p['nombre']}** (Afinidad de centroide: **{afinidades[cluster_pred]}%**)")

        res1, res2, res3 = st.columns(3)
        res1.metric("Gasto Total Proyectado", f"{gasto_nuevo:,.0f} u.m./año")
        res2.metric("Flota Requerida", info_p['flota'].split('(')[0].strip())
        res3.metric("Ventana de Despacho", info_p['frecuencia'].split('/')[0].strip())

        st.markdown(f"""
        <div class="playbook-box">
            <h4>📌 Protocolo Operativo y Comercial Recomendado</h4>
            <ul>
                <li><b>Tipo de Transporte / Cadena:</b> {info_p['flota']}</li>
                <li><b>Frecuencia de Reposición:</b> {info_p['frecuencia']}</li>
                <li><b>Estrategia Comercial Sugerida:</b> {info_p['estrategia']}</li>
                <li><b>Afinidad por Clúster:</b> C0 = {afinidades[0]}% | C1 = {afinidades[1]}% | C2 = {afinidades[2]}%</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# TAB 3: GENERADOR DE ÓRDENES ERP / WMS
# ==============================================================================
with tab3:
    st.subheader("📦 Exportación de Listados Operativos para Integración ERP / WMS")
    st.write("Seleccione el tipo de flota logística para descargar el padrón de clientes segmentados listo para planificación de rutas y bodega.")

    flota_sel = st.selectbox(
        "Filtrar padrón por Tipo de Flota:",
        options=["Todas las flotas"] + sorted(df['Tipo_Flota_Asignada'].unique())
    )
    df_wms = df if flota_sel == "Todas las flotas" else df[df['Tipo_Flota_Asignada'] == flota_sel]

    cols_erp = ['ID_Cliente', 'Perfil_Cliente', 'Canal_Nombre', 'Region_Nombre',
                'Gasto_Total', 'Tipo_Flota_Asignada', 'Frecuencia_Despacho', 'Accion_Comercial']
    st.dataframe(df_wms[cols_erp], use_container_width=True, hide_index=True, height=340)

    csv_bytes = df_wms[cols_erp].to_csv(index=False).encode('utf-8')
    st.download_button(
        label=f"⬇️ Descargar Orden Operativa CSV ({len(df_wms)} registros)",
        data=csv_bytes,
        file_name="orden_despacho_segmentada_erp.csv",
        mime="text/csv"
    )

# ==============================================================================
# TAB 4: MONITOREO DE DATA DRIFT Y AUDITORÍA ÉTICA (SOPORTE TI)
# ==============================================================================
with tab4:
    st.subheader("🛡️ Control de Calidad, Detección de Data Drift y Equidad Ética")
    st.write("Módulo de continuidad operativa (Soporte TI Post-Entrega): compara lotes entrantes contra la línea base de entrenamiento para detectar desviaciones estadísticas (*Data Drift*) y auditar sesgos por canal/región.")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**1. Auditoría de Equidad por Canal y Región (RNF-03)**")
        ct_canal = pd.crosstab(df['Perfil_Cliente'], df['Canal_Nombre'], normalize='index').mul(100).round(1)
        st.dataframe(ct_canal.style.format("{:.1f}%"), use_container_width=True)
        st.caption("Verifica que el clúster minoritario C2 (18.9%) conserve representación multicanal sin exclusión algorítmica.")

    with col_m2:
        st.markdown("**2. Simulador de Monitoreo de Data Drift (Lote Mensual)**")
        factor_inflacion = st.slider(
            "Simular variación de demanda / inflación en lote entrante (%):",
            min_value=-30, max_value=60, value=5, step=5
        )
        df_lote = df[SPEND_COLS] * (1 + factor_inflacion / 100.0)
        log_lote = np.log1p(df_lote)

        base_means = pd.Series(artefacto['baseline_drift']['log_means'])
        base_stds = pd.Series(artefacto['baseline_drift']['log_stds'])
        z_drift = ((log_lote.mean() - base_means).abs() / base_stds).round(3)
        max_drift = float(z_drift.max())

        if max_drift < 0.25:
            st.success(f"🟢 ESTADO SALUDABLE (Drift máximo Z = {max_drift:.3f} < 0.25): Modelo estable, sin reentrenamiento requerido.")
        elif max_drift < 0.50:
            st.warning(f"🟡 ALERTA PREVENTIVA (Drift máximo Z = {max_drift:.3f}): Desviación moderada detectada; monitorear próximo cierre mensual.")
        else:
            st.error(f"🔴 ALERTA CRÍTICA DE DRIFT (Z = {max_drift:.3f} >= 0.50): Activar SLA de Reentrenamiento Programado (Contrato Soporte TI).")

        df_drift_tabla = pd.DataFrame({
            'Categoría': SPEND_COLS,
            'Media Log Base': base_means.round(2).values,
            'Media Log Lote': log_lote.mean().round(2).values,
            'Desviación Drift (Z)': z_drift.values
        })
        st.dataframe(df_drift_tabla, use_container_width=True, hide_index=True)
