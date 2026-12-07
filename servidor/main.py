
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="Servicio de IA - Iris")

# Cargar el conjunto de datos
iris = load_iris()
X = iris.data
y = iris.target

# Entrenar el modelo
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X, y)


# Definir los datos que recibirá la API
class DatosFlor(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Endpoint para comprobar que el servidor funciona
@app.get("/health")
def health():
    return {"estado": "Servidor funcionando correctamente"}


# Endpoint para realizar predicciones
@app.post("/predict")
def predict(datos: DatosFlor):
    entrada = [[
        datos.sepal_length,
        datos.sepal_width,
        datos.petal_length,
        datos.petal_width
    ]]

    prediccion = modelo.predict(entrada)[0]

    return {
        "clase": int(prediccion),
        "nombre": iris.target_names[prediccion].item()
    }
