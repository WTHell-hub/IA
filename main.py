from datos import cargar_y_explorar_datos
from modelos import entrenar_y_evaluar

def main():
    print("========================================")
    print("  INICIANDO PROYECTO DE CLASIFICACIÓN   ")
    print("========================================")
    
    # 1. Llamamos a la función que prepara los datos
    df = cargar_y_explorar_datos()
    
    # 2. Llamamos a la función que entrena y evalúa
    entrenar_y_evaluar(df)
    
    print("\n========================================")
    print("  PROYECTO FINALIZADO CON ÉXITO         ")
    print("========================================")

# Esta línea asegura que el código solo se ejecute si corremos este archivo
if __name__ == "__main__":
    main()