# Este es el archivo para entrenar los 4 modelos de clasificación de pingüinos
# Regresión logística, SVM, árbol de decisión y KNN, y guardo
# cada uno con su escalador y con el DictVectorizer en models/

# importo pickle para guardar cada modelo y no tener que reentrenar
import pickle
# importo seaborn para cargar el dataset
import seaborn as sns
# importo train_test_split, función para separar entrenamiento y prueba
from sklearn.model_selection import train_test_split
# importo StandardScaler para poner las medidas a la misma escala
from sklearn.preprocessing import StandardScaler
# importo DictVectorizer para el one-hot de las columnas de texto
from sklearn.feature_extraction import DictVectorizer
# importo los cuatro modelos de clasificación
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# Cargo el dataset de "penguins" con seaborn y borro las filas con huecos 
# con dropna()
df = sns.load_dataset("penguins")
df = df.dropna()

# Creo un diccionario Especies para traducir las especies a número 0, 1 y 2 con .map()
# la 'y' son las respuestas y 'X' las demás columnas
ESPECIES = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
y = df["species"].map(ESPECIES).values
X = df.drop(columns=["species"])

# Separo las columnas de texto en "categorical"
# y las de número en "numerical" porque hay que prepararlas por separado
categorical = ["island", "sex"]
numerical = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


# Separo el 20% para el test y el resto 80% para entrenar los modelos
# con random_state=1 hago que el reparto sea siempre igual
# con stratify=y para que en train y en test haya la misma proporción de cada especie 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1, stratify=y)

print("Train:", X_train.shape, "Test:", X_test.shape)


# Con StandardScaler escalo solo las numéricas
# y fit solo con train para que el escalador no vea los datos del test
# transform en X_train y X_test
sc = StandardScaler()
sc.fit(X_train[numerical])
X_train[numerical] = sc.transform(X_train[numerical])
X_test[numerical] = sc.transform(X_test[numerical])


# Paso cada fila a diccionario para DictVectorizer
# fit solo con train para que aprenda que islas y sexos hay
# transform para convertir isla y sexo en 0 y 1, y dejar igual las numéricas
train_dict = X_train[categorical + numerical].to_dict(orient="records")
test_dict = X_test[categorical + numerical].to_dict(orient="records")
dv = DictVectorizer(sparse=False)
dv.fit(train_dict)
X_train_final = dv.transform(train_dict)
X_test_final = dv.transform(test_dict)
print("Columnas:", dv.get_feature_names_out())


# Creo la función entrenar_y_guardar para entrenar, evaluar y guardar cada modelo y no repetir código
# Guardo con pickle el escalador sc, el convertidor dv y el modelo
# para que el servidor los pueda usar para preparar un nuevo pingüino igual que en el entrenamiento
def entrenar_y_guardar(nombre, modelo):
    modelo.fit(X_train_final, y_train)
    exactitud = (modelo.predict(X_test_final) == y_test).mean()
    print(f"{nombre}: exactitud = {exactitud:.4f}")
    with open(f"models/{nombre}.pck", "wb") as f:
        pickle.dump((dv, sc, modelo), f)

# Instancio los cuatro modelos y se los paso a la función
entrenar_y_guardar("lr", LogisticRegression(C=100.0, random_state=1))
entrenar_y_guardar("svm", SVC(kernel="linear", C=1.0, random_state=1))
entrenar_y_guardar("dt", DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=1))
entrenar_y_guardar("knn", KNeighborsClassifier(n_neighbors=3, p=2, metric="minkowski"))
