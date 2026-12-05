import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Predicción de Churn", layout="wide")

st.title('Predicción de Abandono de Clientes (Churn)')
st.write('Sube un archivo CSV con los datos de los clientes (con las mismas columnas que el archivo original) para predecir si abandonarán el servicio.')

@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_telco.joblib')

modelo = cargar_modelo()

archivo_subido = st.file_uploader("Elige un archivo CSV", type="csv")

if archivo_subido is not None:
    df = pd.read_csv(archivo_subido)
    st.write("Vista previa de los datos:")
    st.dataframe(df.head())
    
    if st.button('Predecir Abandono'):
        with st.spinner('Realizando predicciones...'):
            try:
                # El pipeline se encarga de todo el preprocesamiento
                predicciones = modelo.predict(df)
                probabilidades = modelo.predict_proba(df)[:, 1]
                
                resultados = df.copy()
                resultados['Predicción'] = ['Cancela (1)' if p == 1 else 'Permanece (0)' for p in predicciones]
                resultados['Probabilidad de Cancelación'] = probabilidades
                
                st.success('Predicciones completadas con éxito')
                
                columnas_mostrar = ['Predicción', 'Probabilidad de Cancelación']
                if 'customerID' in resultados.columns:
                    columnas_mostrar.insert(0, 'customerID')
                    
                st.dataframe(resultados[columnas_mostrar])
                
                # Opción para descargar los resultados
                csv = resultados.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Descargar predicciones como CSV",
                    data=csv,
                    file_name='predicciones_churn.csv',
                    mime='text/csv',
                )
            except Exception as e:
                st.error(f"Ocurrió un error al predecir. Revisa que el archivo tenga el formato correcto. Detalles: {e}")
