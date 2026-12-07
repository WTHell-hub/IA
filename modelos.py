import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

def entrenar_y_evaluar(df_leido):
    """
    Entrena un Árbol de Decisión y un k-NN, evalúa sus métricas,
    y genera las matrices de confusión y gráficos comparativos.
    """
    print("\n--- INICIANDO ENTRENAMIENTO DE MODELOS ---")

    # 1. Separar características (X) y etiquetas (y)
    X = df_leido.drop(columns=['class'])
    y = df_leido['class']

    # 2. Dividir en Entrenamiento (70%) y Prueba (30%)
    # stratify=y asegura que la proporción de clases se mantenga
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # 3. Crear los modelos
    # Usamos 'make_pipeline' para que el escalado se haga automáticamente antes de k-NN
    arbol = DecisionTreeClassifier(criterion='entropy', random_state=42)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

    # 4. Entrenar y predecir
    arbol.fit(X_train, y_train)
    pred_arbol = arbol.predict(X_test)
    
    knn.fit(X_train, y_train)
    pred_knn = knn.predict(X_test)

    # 5. Calcular métricas
    acc_arbol = accuracy_score(y_test, pred_arbol)
    f1_arbol = f1_score(y_test, pred_arbol, average='macro')
    acc_knn = accuracy_score(y_test, pred_knn)
    f1_knn = f1_score(y_test, pred_knn, average='macro')

    print(f"\n🌳 Árbol de Decisión: Accuracy {acc_arbol:.4f} | F1 {f1_arbol:.4f}")
    print(f"🤝 k-NN: Accuracy {acc_knn:.4f} | F1 {f1_knn:.4f}")

    # 6. Validación Cruzada
    cv_arbol = cross_val_score(DecisionTreeClassifier(criterion='entropy', random_state=42), X, y, cv=5)
    cv_knn = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)), X, y, cv=5)
    print(f"\nValidación Cruzada 5-fold:")
    print(f"   - Árbol: {np.mean(cv_arbol):.4f} (+/- {np.std(cv_arbol):.4f})")
    print(f"   - k-NN:  {np.mean(cv_knn):.4f} (+/- {np.std(cv_knn):.4f})")

    # 7. Generar Matrices de Confusión
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    disp_arbol = ConfusionMatrixDisplay(confusion_matrix(y_test, pred_arbol))
    disp_arbol.plot(ax=axes[0], cmap='Blues', colorbar=False)
    axes[0].set_title("Matriz de Confusión: Árbol")
    
    disp_knn = ConfusionMatrixDisplay(confusion_matrix(y_test, pred_knn))
    disp_knn.plot(ax=axes[1], cmap='Oranges', colorbar=False)
    axes[1].set_title("Matriz de Confusión: k-NN")
    
    plt.tight_layout()
    plt.savefig("figuras/matrices_confusion.png", dpi=150)
    plt.close()

    # 8. Generar Gráfico Comparativo
    plt.figure(figsize=(8, 5))
    modelos = ['Árbol', 'k-NN']
    x = np.arange(len(modelos))
    width = 0.35
    
    plt.bar(x - width/2, [acc_arbol, acc_knn], width, label='Accuracy', color='#4C72B0')
    plt.bar(x + width/2, [f1_arbol, f1_knn], width, label='F1-Score', color='#DD8452')
    
    plt.ylabel('Puntuación')
    plt.title('Comparación de Rendimiento de los Modelos')
    plt.xticks(x, modelos)
    plt.ylim(0, 1.1)
    plt.legend()
    
    # Poner números arriba de las barras
    for i, v in enumerate([acc_arbol, acc_knn]):
        plt.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center')
    for i, v in enumerate([f1_arbol, f1_knn]):
        plt.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center')
        
    plt.tight_layout()
    plt.savefig("figuras/comparacion_modelos.png", dpi=150)
    print("\nGráficos de resultados guardados en la carpeta 'figuras'.")
    plt.show()