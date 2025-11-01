from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import RFECV
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def evaluacion_completa(modelos, nombres, X_train, y_train, X_test, y_test):
    """Evalúa y compara todos los modelos"""
    resultados = []
    print("\n=== RESULTADOS DE EVALUACIÓN ===")
    
    for nombre, modelo in zip(nombres, modelos):
        # Predicciones
        y_pred = modelo.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Validación cruzada
        cv_scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring='accuracy')
        mean_cv = cv_scores.mean()
        std_cv = cv_scores.std()

        resultados.append({
            'Modelo': nombre,
            'Accuracy': accuracy,
            'CV Mean': mean_cv,
            'CV Std': std_cv
        })

        print(f"{nombre}: Accuracy={accuracy:.4f} | CV Mean={mean_cv:.4f} | CV Std={std_cv:.4f}")
    
    df_resultados = pd.DataFrame(resultados)
    print("\n=== COMPARACIÓN FINAL ===")
    print(df_resultados.to_string(index=False))
    return df_resultados


def seleccion_caracteristicas(modelo, X_train, y_train, X_test, nombre):
    """Selecciona características con validación cruzada (excepto CatBoost)"""
    if "catboost" in nombre.lower():
        print(f"\n[{nombre}] se omite RFECV (CatBoost maneja internamente la selección de características).")
        return X_train, X_test  # devuelve los mismos datos
    
    from sklearn.feature_selection import RFECV
    from sklearn.model_selection import StratifiedKFold

    selector = RFECV(
        estimator=modelo,
        step=1,
        cv=StratifiedKFold(5),
        scoring='accuracy',
        min_features_to_select=10,
        n_jobs=-1
    )
    selector.fit(X_train, y_train)
    X_train_sel = selector.transform(X_train)
    X_test_sel = selector.transform(X_test)

    print(f"\n[{nombre}] Características seleccionadas: {selector.n_features_}")
    return X_train_sel, X_test_sel

