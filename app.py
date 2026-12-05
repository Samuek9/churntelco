import streamlit as st
import pandas as pd
import joblib
import pickle
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Predicción de Churn", layout="wide")

# --- DEFINICIÓN DE CLASES Y FUNCIONES REQUERIDAS POR EL MODELO ---
def limpiar(X):
    datos = X.copy()
    datos['TotalCharges'] = pd.to_numeric(datos['TotalCharges'], errors='coerce')
    datos.loc[(datos['tenure'] == 0) & datos['TotalCharges'].isna(), 'TotalCharges'] = 0
    datos['SeniorCitizen'] = datos['SeniorCitizen'].astype(str)
    for col in datos.select_dtypes(include='object'):
        datos[col] = datos[col].astype('category')
    return datos

def columnas_categoricas(datos):
    return [c for c in datos.select_dtypes(exclude=np.number) if c != 'Contract']

class PreparacionTelco(BaseEstimator, TransformerMixin):
    def fit(self, X, y):
        # Se importa localmente para evitar que Streamlit intente cargar ydata_profiling al iniciar el servidor
        from ydata_profiling import ProfileReport
        datos = limpiar(X)
        datos['Churn'] = pd.Categorical(np.where(np.asarray(y) == 1, 'Yes', 'No'))
        reporte = ProfileReport(datos, minimal=True,
                                correlations={'auto': {'calculate': True}},
                                progress_bar=False, pool_size=1)
        self.asociaciones_ = reporte.get_description().correlations['auto']
        relevancia = self.asociaciones_['Churn'].drop('Churn').fillna(0)
        orden = relevancia[relevancia >= 0.10].sort_values(ascending=False).index
        self.columnas_ = []
        for col in orden:
            if all(self.asociaciones_.loc[col, otra] <= 0.80 for otra in self.columnas_):
                self.columnas_.append(col)
        return self

    def transform(self, X):
        datos = limpiar(X)[self.columnas_].copy()
        for col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']:
            if col in datos:
                datos[col] = datos[col].astype('object').replace({'No internet service': 'No'})
        for col in datos:
            if set(datos[col].dropna().unique()) <= {'Yes', 'No'}:
                datos[col] = datos[col].map({'No': 0, 'Yes': 1}).astype(int)
        if 'SeniorCitizen' in datos:
            datos['SeniorCitizen'] = datos['SeniorCitizen'].astype(int)
        return datos

# --- CARGAR RECURSOS CON SOPORTE DE COMPATIBILIDAD ---
@st.cache_resource
def cargar_modelo():
    try:
        with open('modelo_telco.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e1:
        try:
            return joblib.load('modelo_telco.joblib')
        except Exception as e2:
            raise Exception(f"Fallo la carga de pickle ({e1}) y joblib ({e2})")

@st.cache_data
def cargar_datos_drive():
    id_archivo = '1-Rj08U2L1sYmSMYUX89-UtUJZ4YFHK3X'
    url = f'https://drive.google.com/uc?export=download&id={id_archivo}'
    return pd.read_csv(url)

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"Error crítico al cargar el modelo: {e}. Asegúrate de que 'modelo_telco.pkl' o 'modelo_telco.joblib' estén subidos en el mismo directorio.")
    st.stop()

st.title('🔮 Predicción de Abandono de Clientes (Churn)')
st.write('Esta aplicación predice la probabilidad de que un cliente abandone el servicio utilizando un modelo Gradient Boosting optimizado.')

# --- CARGA AUTOMÁTICA DEL ARCHIVO BASE ---
try:
    df = cargar_datos_drive()
    st.success("✨ Base de datos oficial conectada exitosamente desde Google Drive.")
except Exception as e:
    st.error(f"No se pudo cargar el archivo desde Google Drive. Detalles: {e}")
    df = None

# --- PROCESAR PREDICCIONES ---
if df is not None:
    st.subheader("Vista previa de los datos oficiales")
    st.dataframe(df.head(10))

    if st.button('🚀 Predecir Abandono'):
        with st.spinner('Realizando predicciones...'):
            try:
                predicciones = modelo.predict(df)
                probabilidades = modelo.predict_proba(df)[:, 1]

                resultados = df.copy()
                resultados['Predicción'] = ['Cancela (1)' if p == 1 else 'Permanece (0)' for p in predicciones]
                resultados['Probabilidad de Cancelación'] = probabilidades

                st.success('¡Predicciones completadas con éxito!')

                col_pred, col_stats = st.columns([2, 1])

                with col_pred:
                    st.subheader("Resultados de Predicción")
                    columnas_mostrar = ['Predicción', 'Probabilidad de Cancelación']
                    if 'customerID' in resultados.columns:
                        columnas_mostrar.insert(0, 'customerID')
                    st.dataframe(resultados[columnas_mostrar])

                with col_stats:
                    st.subheader("Resumen")
                    cancelan = (predicciones == 1).sum()
                    permanecen = (predicciones == 0).sum()
                    st.metric("Clientes que cancelarían", f"{cancelan} ({cancelan/len(df)*100:.1f}%)")
                    st.metric("Clientes que permanecen", f"{permanecen} ({permanecen/len(df)*100:.1f}%)")

                # Descarga de resultados
                csv = resultados.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Descargar predicciones completas como CSV",
                    data=csv,
                    file_name='predicciones_churn.csv',
                    mime='text/csv',
                )
            except Exception as e:
                st.error(f"Ocurrió un error al realizar las predicciones. Detalles: {e}")
