# Instalación (solo una vez en consola)
# pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm catboost scikit-optimize

# Importaciones básicas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification
from sklearn.preprocessing import LabelEncoder
