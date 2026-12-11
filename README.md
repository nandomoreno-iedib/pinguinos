# Clasificador de pingüinos de Palmer

Proyecto de la tarea del lliurament 3 del módulo de Programación de Inteligencia Artificial (IEDIB).

He entrenado 4 modelos para clasificar la especie de los pingüinos (Adelie, Chinstrap o Gentoo): regresión logística, SVM, árbol de decisión y KNN. He usado todas las demás columnas del dataset: la isla, el sexo, las medidas del pico y de la aleta y la masa corporal.

Primero he borrado las filas con datos que faltaban y he separado los datos en un 80 % para entrenar y un 20 % para el test. Las columnas de texto (isla y sexo) las he convertido con one-hot usando DictVectorizer, y las numéricas las he escalado con StandardScaler.

Los modelos están guardados en la carpeta models y se pueden usar desde un servidor hecho con Flask. Cada modelo tiene su ruta: /predict/lr, /predict/svm, /predict/dt y /predict/knn.

## Cómo lo ejecuto

1. Crear el entorno con `conda env create -f environment.yml` y activarlo con `conda activate pinguinos`
2. Entrenar los modelos con `python train_models.py`
3. Arrancar el servidor con `python penguins_predict_app.py`
4. En otra terminal, ejecutar el cliente con `python client.py`, que hace 2 peticiones a cada modelo