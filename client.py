# Con este archivo creo un cliente para hacer peticiones al servidor Flask con los 4 modelos
# para clasificar pingüinos y muestro las respuestas de cada uno

# importo requests librería para hacer peticiones HTTP desde python
import requests

# Dirección para realizar la petición, el nombre del modelo irá al final
URL = "http://127.0.0.1:8000/predict/"

# Lista de 2 pingüinos de prueba, uno con medidas típicas de Adelie y otro de Gentoo
pinguinos = [
    {"island": "Torgersen", "bill_length_mm": 38.5, "bill_depth_mm": 18.5,
     "flipper_length_mm": 188, "body_mass_g": 3600, "sex": "Female"},
    {"island": "Biscoe", "bill_length_mm": 48.0, "bill_depth_mm": 15.0,
     "flipper_length_mm": 220, "body_mass_g": 5300, "sex": "Male"},
]

# Creo un bucle para recorrer los 4 modelos con cada ejemplo de pingüino
# 2 peticiones de ejemplos por modelo
for modelo in ["lr", "svm", "dt", "knn"]:
    # Imprimo un título por modelo
    print(f"\n Modelo: {modelo}")
    # Bucle interior para cada modelo recorre los 2 pingüinos de ejemplo
    for pinguino in pinguinos:
        # Envía el pingüino por POST, une URL y el tipo de modelo, y con json=pinguino convierte el diccionario en JSON
        respuesta = requests.post(URL + modelo, json=pinguino)
        # Convierto la respuesta del servidor en diccionario para mostrarla
        print(f"Pingüino {pinguino} → {respuesta.json()}")

