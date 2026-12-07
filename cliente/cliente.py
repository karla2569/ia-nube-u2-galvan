import requests

# URL base del servidor (en local usa 127.0.0.1:8000; luego cámbiala por la de Render)
URL_BASE = "https://ia-nube-u2-galvan-1.onrender.com"


def consumir_servicio():
    # 1. Verificar que el servidor esté activo consultando /health
    print("Verificando estado del servidor...")
    respuesta_health = requests.get(f"{URL_BASE}/health")
    print("Respuesta /health:", respuesta_health.json())

    # 2. Definir los datos de entrada según el contrato de la API (DatosFlor)
    datos_flor = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    # 3. Enviar petición POST al endpoint /predict para obtener la clasificación
    print("\nEnviando datos para predicción...")
    respuesta_predict = requests.post(f"{URL_BASE}/predict", json=datos_flor)

    # 4. Mostrar el resultado devuelto por el servidor
    if respuesta_predict.status_code == 200:
        print("Respuesta /predict:", respuesta_predict.json())
    else:
        print("Error en la petición:", respuesta_predict.status_code, respuesta_predict.text)


if __name__ == "__main__":
    consumir_servicio()