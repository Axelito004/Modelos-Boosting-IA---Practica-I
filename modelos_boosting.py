from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from skopt import BayesSearchCV
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from lightgbm import LGBMClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
import sys, os

class HiddenPrints:
    """Context manager para silenciar toda la salida a consola temporalmente"""
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout



# ===== XGBOOST =====
def xgboost_basico(X_train, X_test, y_train, y_test):
    model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"XGBoost - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def xgboost_optimizado(X_train, X_test, y_train, y_test):
    param_grid = {'max_depth': [3, 6, 9], 'learning_rate': [0.01, 0.1, 0.2], 'n_estimators': [100, 200], 'subsample': [0.8, 1.0]}
    grid = GridSearchCV(xgb.XGBClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    print(f"XGBoost - Precisión optimizada: {accuracy_score(y_test, y_pred):.4f}")
    return best_model, y_pred

# ===== LIGHTGBM =====
def lightgbm_basico(X_train, X_test, y_train, y_test):
    model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"LightGBM - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def lightgbm_optimizado(X_train, X_test, y_train, y_test):
    """Entrena un modelo LightGBM en silencio total"""
    print("\nEntrenando LightGBM (optimizado)...")

    base_model = LGBMClassifier(
        learning_rate=0.05,
        n_estimators=150,
        num_leaves=31,
        min_gain_to_split=0.0,
        min_data_in_leaf=20,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        verbose=-1
    )

    param_grid = {
        'max_depth': [3, 5, 7],
        'num_leaves': [15, 31, 63],
        'learning_rate': [0.05, 0.1]
    }

    with HiddenPrints():            # 🚫 silencia toda salida interna
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            verbose=0,
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"LightGBM - Precisión optimizada: {acc:.4f}")

    return best_model, acc

# ===== CATBOOST =====
def catboost_basico(X_train, X_test, y_train, y_test):
    cat_features = ['categoria_1', 'categoria_2']
    model = CatBoostClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, cat_features=cat_features,
                            random_state=42, verbose=0)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"CatBoost - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def catboost_optimizado(X_train, X_test, y_train, y_test):
    cat_features = ['categoria_1', 'categoria_2']
    search_spaces = {'depth': [4, 5, 6, 7, 8], 'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                    'l2_leaf_reg': [1, 3, 5, 7, 9], 'iterations': [100, 200, 300]}
    bayes = BayesSearchCV(CatBoostClassifier(cat_features=cat_features, random_state=42, verbose=0),
                        search_spaces, n_iter=10, cv=3, scoring='accuracy', n_jobs=-1, random_state=42, verbose=1)
    bayes.fit(X_train, y_train)
    best_model = bayes.best_estimator_
    y_pred = best_model.predict(X_test)
    print(f"CatBoost - Precisión optimizada: {accuracy_score(y_test, y_pred):.4f}")
    return best_model, y_pred
