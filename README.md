# Proyecto: Clasificación de Vinos mediante Aprendizaje Supervisado

**Asignatura:** Inteligencia Artificial
**Autor:** Wandiliel Torres Hernández
**Descripción:** Implementación y comparación de un Árbol de Decisión y el algoritmo k-NN para la clasificación de variedades de vino basadas en sus propiedades químicas.

## 1. Problemática
El objetivo del proyecto es predecir la variedad (clase 0, 1 o 2) a la que pertenece una muestra de vino, utilizando únicamente sus 13 características químicas (alcohol, acidez, magnesio, flavonoides, entre otras). Se busca comparar el rendimiento de un modelo lógico-simbólico frente a un modelo basado en instancias.

## 2. Dataset
Se utilizó el dataset público *Wine* (UCI Machine Learning Repository), el cual contiene 178 muestras y 3 clases diferentes. 
Para garantizar la reproducibilidad y evitar problemas de conexión, el script `datos.py` importa el dataset directamente desde `scikit-learn` y genera un archivo local en formato CSV (`datos/wine.csv`).

## 3. Algoritmos y Metodología
Se implementaron dos algoritmos de clasificación:
*   **Árbol de Decisión:** Configurado con el criterio de entropía (aproximación al algoritmo ID3) para reducir el desorden en cada división.
*   **k-NN (k-Vecinos más Cercanos):** Configurado con k=5. Se aplicó una estandarización de los datos (`StandardScaler`) previa al entrenamiento, debido a que el algoritmo se basa en distancias y las variables del dataset tienen escalas muy dispares.

**Configuración Experimental:**
*   División de datos: 70% para entrenamiento y 30% para prueba (con estratificación para mantener la proporción de clases).
*   Validación: Validación cruzada de 5 particiones (5-fold) para comprobar la estabilidad de los modelos.
*   Métricas de evaluación: Exactitud (Accuracy), F1-Score (macro) y Matrices de Confusión.

## 4. Requisitos del Entorno
Para ejecutar el código es necesario tener Python 3 instalado, junto con las siguientes librerías:
```bash
pip install pandas numpy matplotlib scikit-learn