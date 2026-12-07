import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
import os

def cargar_y_explorar_datos():
    """
    Esta función se encarga de obtener los datos, guardarlos en un CSV local,
    leerlos de vuelta y generar un gráfico de exploración.
    Retorna el DataFrame con los datos limpios.
    """
    print("--- INICIANDO CARGA DE DATOS ---")

    # 1. Crear las carpetas necesarias si no existen
    os.makedirs("datos", exist_ok=True)
    os.makedirs("resultados", exist_ok=True)
    os.makedirs("figuras", exist_ok=True)

    # 2. Cargar los datos desde la librería de scikit-learn
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['class'] = wine.target

    # 3. Guardar los datos en un archivo CSV local
    ruta_csv = "datos/wine.csv"
    df.to_csv(ruta_csv, index=False)
    print(f"Archivo CSV creado y guardado en -> {ruta_csv}")

    # 4. Leer el archivo CSV con Pandas para simular un flujo real
    df_leido = pd.read_csv(ruta_csv)

    print("\n¡Datos cargados desde el CSV correctamente!")
    print("Filas y columnas:", df_leido.shape)
    print("\nValores faltantes totales:", df_leido.isnull().sum().sum())
    
    # 5. Guardar tabla de resumen estadístico
    resumen = df_leido.describe().T
    resumen.to_csv("resultados/resumen_dataset.csv")

    # 6. Generar gráfico de distribución de clases
    conteo = df_leido['class'].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    conteo.plot(kind="bar", color=["#4C72B0", "#DD8452", "#55A868"])
    plt.title("Distribución de variedades de vino")
    plt.xlabel("Clase (Variedad)")
    plt.ylabel("Cantidad de muestras")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("figuras/distribucion_clases.png", dpi=150)
    plt.close() # Cierra la figura para liberar memoria
    print("Gráfico de exploración guardado.")

    # Retornamos el DataFrame para que otro archivo lo pueda usar
    return df_leido