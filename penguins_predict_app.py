# Este archivo es para el servidor Flask que da acceso a los 4 modelos para predecir pingüinos
# cada modelo tiene su ruta: /predict/lr, /predict/svm, /predict/dt, /predict/knn

# Importo pickle para cargar los archivos .pck que guardó train_models.py
import pickle
# importo Flask para crear el servidor, jsonify para convertir un diccionario Python en respuesta Json
# request para leer lo que envía el cliente
from flask import Flask, jsonify, request
# Importo la función predict_single del archivo penguins_predict_service.py
from penguins_predict_service import predict_single

# Creo el servidor con el nombre de "penguins-predict"
app = Flask("penguins-predict")

# Al arrancar el servidor, cargo los 4 modelos en un diccionario una sola vez,
# así no tiene que abrir los archivos en cada petición y así mejoro la eficiencia
# Primero creo un diccionario vacío 'modelos'
modelos = {}
# con un bucle for recorro la lista con los nombres de los cuatro modelos
for nombre in ["lr", "svm", "dt", "knn"]:
    # En cada vuelta dentro de models/ lee el archivo en binario 'rb'
    with open(f"models/{nombre}.pck", "rb") as f:
        # Guardo en el diccionario con su nombre como clave, el dv, sc y el modelo
        # que creé en el entrenamiento
        modelos[nombre] = pickle.load(f)

# Con @app.route() le indico al servidor que cuando llegue una petición POST a /predict/<modelo>
# ejecute la función 'predict' la parte del modelo de la dirección dice que modelo usar
@app.route("/predict/<modelo>", methods=["POST"])
def predict(modelo):
    # Si el modelo pasado en la petición no existe, lanza mensaje de error
    # con el 404 no encontrado
    if modelo not in modelos:
        return jsonify({"error": f"Modelo '{modelo}' no existe. Usa: lr, svm, dt o knn"}), 404

    # Si existe, se convierte el JSON a un diccionario de python
    pinguino = request.get_json()
    # Desempaqueto la tupla (dv, sc, modelo) en tres variables
    dv, sc, model = modelos[modelo]
    # Obtengo la clase y la especie con la función predict_single
    clase, especie = predict_single(pinguino, dv, sc, model)
    # Devuelve un diccionario con la respuesta
    # y jsonify lo convierte a JSON
    return jsonify({"modelo": modelo, "clase": clase, "especie": especie})

# Solo si ejecuto este archivo directamente se arranca el servidor
if __name__ == "__main__":
    # Enciendo el servidor en modo desarrollo para mostrar los detalles
    # escucha en el puerto 8000
    app.run(debug=True, port=8000)

