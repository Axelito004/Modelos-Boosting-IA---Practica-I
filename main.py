# main.py
# ==========================================
# Flujo principal de la guía de Boosting en Python
# ==========================================

# Importar módulos propios
import warnings
from preparacion_datos import crear_dataset_ejemplo
from modelos_boosting import (
    xgboost_optimizado,
    lightgbm_optimizado,
    catboost_optimizado
)
from evaluacion_y_caracteristicas import evaluacion_completa, seleccion_caracteristicas
from visualizacion_resultados import visualizar_resultados

# Paso 1: Crear datos
print("\n=== CREACIÓN DEL DATASET ===")
X, y = crear_dataset_ejemplo()
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Datos de entrenamiento: {X_train.shape}, de prueba: {X_test.shape}")

# Paso 2: Entrenar modelos optimizados
print("\n=== ENTRENANDO MODELOS ===")
model_xgb_opt, _ = xgboost_optimizado(X_train, X_test, y_train, y_test)
model_lgb_opt, _ = lightgbm_optimizado(X_train, X_test, y_train, y_test)
model_cb_opt, _ = catboost_optimizado(X_train, X_test, y_train, y_test)

# Paso 3: Evaluación comparativa
print("\n=== EVALUACIÓN DE MODELOS ===")
warnings.filterwarnings("ignore", category=UserWarning)
modelos = [model_xgb_opt, model_lgb_opt, model_cb_opt]
nombres = ["XGBoost", "LightGBM", "CatBoost"]
resultados_df = evaluacion_completa(modelos, nombres, X_train, y_train, X_test, y_test)

# Paso 4: Selección de características
print("\n=== SELECCIÓN DE CARACTERÍSTICAS ===")
for modelo, nombre in zip(modelos, nombres): 
    X_train_sel, X_test_sel = seleccion_caracteristicas(modelo, X_train, y_train, X_test, nombre)
    modelo.fit(X_train_sel, y_train)
    acc = modelo.score(X_test_sel, y_test)
    print(f"{nombre} - Accuracy tras selección: {acc:.4f}")


# Paso 5: Visualización final
print("\n=== VISUALIZACIÓN FINAL ===")
visualizar_resultados(resultados_df, modelos, X_train, X_test, y_test, model_xgb_opt)
