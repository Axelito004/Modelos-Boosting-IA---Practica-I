import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

def visualizar_resultados(resultados_df, modelos, X_train, X_test, y_test, model_xgb_opt):
    """Genera visualizaciones de rendimiento y matriz de confusión"""

    print("\n=== GENERANDO VISUALIZACIONES ===")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Gráfico 1: Accuracy
    axes[0, 0].bar(resultados_df['Modelo'], resultados_df['Accuracy'], color='skyblue')
    axes[0, 0].set_title('Comparación de Accuracy')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.7)

    # Gráfico 2: Validación cruzada
    axes[0, 1].bar(resultados_df['Modelo'], resultados_df['CV Mean'],
                yerr=resultados_df['CV Std'], capsize=5, color='orange')
    axes[0, 1].set_title('Validación Cruzada (5-fold)')
    axes[0, 1].set_ylabel('CV Mean')

    # Gráfico 3: Importancia de características (XGBoost)
    importancias = model_xgb_opt.feature_importances_
    indices = np.argsort(importancias)[::-1]
    top_n = min(10, len(indices))
    axes[1, 0].bar(range(top_n), importancias[indices][:top_n], color='green')
    axes[1, 0].set_title('Top 10 Características Importantes (XGBoost)')
    axes[1, 0].set_xticks(range(top_n))
    axes[1, 0].set_xticklabels(X_train.columns[indices][:top_n], rotation=45, ha='right')

    # Gráfico 4: Matriz de confusión del mejor modelo
    mejor_modelo_idx = resultados_df['Accuracy'].idxmax()
    mejor_modelo_nombre = resultados_df.loc[mejor_modelo_idx, 'Modelo']
    mejor_modelo = modelos[mejor_modelo_idx]
    y_pred_best = mejor_modelo.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
    axes[1, 1].set_title(f'Matriz de Confusión - {mejor_modelo_nombre}')
    axes[1, 1].set_xlabel('Predicho')
    axes[1, 1].set_ylabel('Real')

    plt.tight_layout()
    plt.show()

