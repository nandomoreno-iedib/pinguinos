# Este archivo tiene la función que usa el servidor para predecir a partir de datos
# la especie de un pingüino

# Importo pandas para crear una tabla con un pingüino
import pandas as pd

# Lista para traducir los números 0,1 y 2, al nombre de la especie
ESPECIES = ["Adelie", "Chinstrap", "Gentoo"]

# Lista para las columnas numéricas para separar las que hay que escalar
NUMERICAL = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

# Función que recibe los parámetros de datos del pingüino, dv, sc y el modelo
def predict_single(pinguino, dv, sc, model):
    # Creo variable df para crear tabla de 1 fila porque el escalador aprendió con una tabla igual
    df = pd.DataFrame([pinguino])
    # Escalo las columnas numéricas con el mismo escalador del entrenamiento
    df[NUMERICAL] = sc.transform(df[NUMERICAL])
    # Paso la fila a diccionario y hago one-hot con el mismo dv
    x = dv.transform(df.to_dict(orient="records"))
    # Predigo y cojo el único resultado y lo paso a int porque jsonify no entiende los tipos de Numpy
    clase = int(model.predict(x)[0])
    # La función retorna el número y el nombre de la especie
    return clase, ESPECIES[clase]

