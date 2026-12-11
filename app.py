import streamlit as st
import pandas as pd
import joblib

st.title('Predicción de abandono de clientes')
st.write('Ingrese los datos de un cliente para predecir si cancelará o permanecerá en la empresa.')

@st.cache_resource
def cargar_modelo():
    return joblib.load('preprocesador.joblib'), joblib.load('modelo_telco.joblib')

preprocesador, modelo = cargar_modelo()

binarias = ['OnlineSecurity', 'TechSupport', 'OnlineBackup', 'DeviceProtection',
            'StreamingMovies', 'StreamingTV', 'PaperlessBilling', 'Dependents', 'Partner']

def preparar(datos):
    datos = datos.copy()
    for col in binarias:
        datos[col] = datos[col].replace({'No internet service': 'No'}).map({'No': 0, 'Yes': 1})
    return datos

with st.form('cliente'):
    c1, c2 = st.columns(2)
    with c1:
        contrato = st.selectbox('Contrato', ['Month-to-month', 'One year', 'Two year'])
        antiguedad = st.number_input('Antigüedad (meses)', min_value=0, max_value=120, value=5)
        internet = st.selectbox('Internet', ['DSL', 'Fiber optic', 'No'])
        pago = st.selectbox('Método de pago', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
        mayor = st.selectbox('¿Adulto mayor?', [0, 1], format_func=lambda v: 'Sí' if v else 'No')
        pareja = st.selectbox('¿Tiene pareja?', ['No', 'Yes'])
        dependientes = st.selectbox('¿Tiene personas a cargo?', ['No', 'Yes'])
    with c2:
        seguridad = st.selectbox('Seguridad en línea', ['No', 'Yes'])
        soporte = st.selectbox('Soporte técnico', ['No', 'Yes'])
        respaldo = st.selectbox('Respaldo en línea', ['No', 'Yes'])
        proteccion = st.selectbox('Protección del dispositivo', ['No', 'Yes'])
        peliculas = st.selectbox('Streaming de películas', ['No', 'Yes'])
        television = st.selectbox('Streaming de televisión', ['No', 'Yes'])
        factura = st.selectbox('Factura electrónica', ['No', 'Yes'])
    enviar = st.form_submit_button('Realizar predicción')

if enviar:
    datos = pd.DataFrame([{'Contract': contrato, 'tenure': antiguedad,
        'OnlineSecurity': seguridad, 'TechSupport': soporte, 'InternetService': internet,
        'PaymentMethod': pago, 'OnlineBackup': respaldo, 'DeviceProtection': proteccion,
        'StreamingMovies': peliculas, 'StreamingTV': television, 'PaperlessBilling': factura,
        'Dependents': dependientes, 'Partner': pareja, 'SeniorCitizen': mayor}])
    servicios = ['OnlineSecurity', 'TechSupport', 'OnlineBackup', 'DeviceProtection', 'StreamingMovies', 'StreamingTV']
    if internet == 'No' and (datos[servicios] == 'Yes').any().any():
        st.warning('Si el cliente no tiene internet, sus servicios de internet deben estar en No.')
    else:
        entrada = preprocesador.transform(preparar(datos)[list(preprocesador.feature_names_in_)])
        pred = modelo.predict(entrada)[0]
        if pred == 1:
            st.warning('Predicción: el cliente cancela.')
        else:
            st.success('Predicción: el cliente permanece.')
        if hasattr(modelo, 'predict_proba'):
            puntuacion = modelo.predict_proba(entrada)[0, 1]
            st.metric('Puntuación de abandono', f'{puntuacion:.2%}')
        st.caption('Resultado estimado del modelo; no garantiza lo que ocurrirá.')
