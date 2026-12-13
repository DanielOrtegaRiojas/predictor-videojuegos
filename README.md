# Predictor de ventas de videojuegos

Proyecto final de Ciencia de Datos (TecNM Saltillo). Pagina web hecha con Streamlit que usa el modelo
de regresion del video 2 (Gradient Boosting entrenado con el dataset *Video Game Sales*).

- `app.py`: la pagina.
- `modelo_regresion.joblib`: pipeline completo (preprocesamiento + modelo) guardado con `joblib`.
- `requirements.txt`: librerias; `scikit-learn` fija la misma version con la que se entreno el modelo.

Para correrla en local: `pip install -r requirements.txt` y luego `streamlit run app.py`.
