import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predictor de ventas de videojuegos", page_icon="🎮")


@st.cache_resource
def cargar_modelo():
    # Pipeline completo (preprocesador + Gradient Boosting) entrenado en el notebook del video 2
    return joblib.load("modelo_regresion.joblib")


@st.cache_data
def cargar_opciones():
    # Las opciones salen del propio modelo: son las categorias que vio al entrenar
    ohe = cargar_modelo().named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    opciones = []
    for categorias, raras in zip(ohe.categories_, ohe.infrequent_categories_):
        raras = set() if raras is None else set(raras)
        opciones.append(sorted(c for c in categorias if c not in raras))
    return opciones  # [plataformas, generos, publishers frecuentes]


model = cargar_modelo()
plataformas, generos, publishers = cargar_opciones()
OTRO = "Otro (poco frecuente)"

st.title("🎮 Predictor de ventas de videojuegos")
st.write(
    "Elige las características de un videojuego y el modelo estima sus **ventas globales "
    "en millones de copias**. Modelo: Gradient Boosting entrenado con el dataset *Video Game Sales*."
)

col1, col2 = st.columns(2)
with col1:
    plataforma = st.selectbox("Plataforma", plataformas, index=plataformas.index("PS4") if "PS4" in plataformas else 0)
    genero = st.selectbox("Género", generos, index=generos.index("Action") if "Action" in generos else 0)
with col2:
    anio = st.number_input("Año de lanzamiento", min_value=1980, max_value=2030, value=2015, step=1)
    publisher = st.selectbox("Publisher", publishers + [OTRO],
                             index=publishers.index("Activision") if "Activision" in publishers else 0)

if st.button("Predecir ventas", type="primary"):
    datos = pd.DataFrame([{
        "Platform": plataforma,
        "Year": int(anio),
        "Genre": genero,
        # un publisher que el modelo no conoce cae en la categoria "poco frecuente"
        "Publisher": "Otro" if publisher == OTRO else publisher,
    }])
    prediccion = float(model.predict(datos)[0])
    prediccion = max(prediccion, 0.0)  # las ventas no pueden ser negativas
    st.metric("Ventas globales estimadas", f"{prediccion:.2f} millones de copias")
    st.caption(
        "Es una estimación: el modelo solo usa plataforma, año, género y publisher, "
        "por eso explica alrededor del 10 % de la variación de las ventas (R² ≈ 0.10)."
    )
    with st.expander("Datos que se enviaron al modelo"):
        st.dataframe(datos, hide_index=True)
