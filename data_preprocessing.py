"""
Data Preprocessing Script
Préparation des données financières pour modélisation ML
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================
print("="*80)
print("ÉTAPE 1 - CHARGEMENT DES DONNÉES")
print("="*80)

train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')

print(f"✓ Train: {train_df.shape}")
print(f"✓ Test: {test_df.shape}")

# ============================================================================
# 2. IDENTIFICATION DES COLONNES À SUPPRIMER
# ============================================================================
print("\n" + "="*80)
print("ÉTAPE 2 - SÉLECTION DES FEATURES PAR MI")
print("="*80)

target_col = 'Target'
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = train_df.select_dtypes(include=['object', 'category']).columns.tolist()

if target_col in numeric_cols:
    numeric_cols.remove(target_col)
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

print(f"Variables numériques: {len(numeric_cols)}")
print(f"Variables catégorielles: {len(categorical_cols)}")

# Calculer MI pour les variables numériques
X_numeric = train_df[numeric_cols].fillna(train_df[numeric_cols].median())
y = train_df[target_col]

mi_numeric = mutual_info_classif(X_numeric, y, random_state=42)
mi_numeric_df = pd.DataFrame({
    'Variable': numeric_cols,
    'MI_Score': mi_numeric
}).sort_values('MI_Score', ascending=False)

print("\n📊 Mutual Information - Variables Numériques:")
print(mi_numeric_df.to_string(index=False))

# Calculer MI pour les variables catégorielles
mi_categorical_list = []
for col in categorical_cols:
    try:
        le = LabelEncoder()
        mask = train_df[col].notna()
        if mask.sum() > 0:
            encoded = le.fit_transform(train_df.loc[mask, col].astype(str))
            X_cat = np.zeros(len(train_df))
            X_cat[:] = -1
            X_cat[mask] = encoded
            
            mi = mutual_info_classif(X_cat.reshape(-1, 1), y, random_state=42, discrete_features=True)
            mi_categorical_list.append({'Variable': col, 'MI_Score': mi[0]})
    except:
        pass

mi_categorical_df = pd.DataFrame(mi_categorical_list).sort_values('MI_Score', ascending=False)

print("\n📊 Mutual Information - Variables Catégorielles (Top 10):")
print(mi_categorical_df.head(10).to_string(index=False))

# Sélectionner les features avec MI >= 0.01
mi_threshold = 0.01
important_numeric = mi_numeric_df[mi_numeric_df['MI_Score'] >= mi_threshold]['Variable'].tolist()
important_categorical = mi_categorical_df[mi_categorical_df['MI_Score'] >= mi_threshold]['Variable'].tolist()

# Supprimer 'ID'
important_categorical = [col for col in important_categorical if col != 'ID']

print(f"\n✅ Features sélectionnées (MI >= {mi_threshold}):")
print(f"   Numériques: {len(important_numeric)} - {important_numeric}")
print(f"   Catégorielles: {len(important_categorical)} - {important_categorical}")

# ============================================================================
# 3. CRÉER LES DATASETS NETTOYÉS
# ============================================================================
print("\n" + "="*80)
print("ÉTAPE 3 - CRÉATION DES DATASETS NETTOYÉS")
print("="*80)

features_to_keep = important_numeric + important_categorical
train_clean = train_df[features_to_keep + [target_col]].copy()
test_clean = test_df[features_to_keep].copy()

print(f"✓ Train: {train_clean.shape}")
print(f"✓ Test: {test_clean.shape}")
print(f"✓ Valeurs manquantes Train: {train_clean.isnull().sum().sum()}")
print(f"✓ Valeurs manquantes Test: {test_clean.isnull().sum().sum()}")

# ============================================================================
# 4. IMPUTATION DES VALEURS MANQUANTES
# ============================================================================
print("\n" + "="*80)
print("ÉTAPE 4 - IMPUTATION DES VALEURS MANQUANTES")
print("="*80)

# Variables numériques: KNN imputation
if len(important_numeric) > 0:
    print(f"\n🔧 Variables numériques -> KNN Imputer (k=5)")
    knn_imputer = KNNImputer(n_neighbors=5)
    train_clean[important_numeric] = knn_imputer.fit_transform(train_clean[important_numeric])
    test_clean[important_numeric] = knn_imputer.transform(test_clean[important_numeric])
    print(f"   ✓ Imputation complétée")

# Variables catégorielles: Mode
if len(important_categorical) > 0:
    print(f"\n🔧 Variables catégorielles -> Mode (valeur la plus fréquente)")
    mode_imputer = SimpleImputer(strategy='most_frequent')
    train_clean[important_categorical] = mode_imputer.fit_transform(train_clean[important_categorical])
    test_clean[important_categorical] = mode_imputer.transform(test_clean[important_categorical])
    print(f"   ✓ Imputation complétée")

print(f"\n✅ Vérification post-imputation:")
print(f"   Train: {train_clean.isnull().sum().sum()} valeurs manquantes")
print(f"   Test: {test_clean.isnull().sum().sum()} valeurs manquantes")

# ============================================================================
# 5. ENCODING ET NORMALISATION
# ============================================================================
print("\n" + "="*80)
print("ÉTAPE 5 - ENCODING ET NORMALISATION")
print("="*80)

# Séparer features et target
X_train = train_clean.drop(target_col, axis=1)
y_train = train_clean[target_col]
X_test = test_clean.copy()

# Encoder les variables catégorielles
print(f"\n🔤 Encoding des variables catégorielles:")
label_encoders = {}

for col in important_categorical:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    
    # Gérer les valeurs inconnues dans le test set
    X_test[col] = X_test[col].astype(str)
    X_test[col] = X_test[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
    X_test[col] = le.transform(X_test[col])
    
    label_encoders[col] = le
    print(f"   ✓ {col}: {len(le.classes_)} catégories encodées")

# Normaliser les variables numériques
print(f"\n📊 Normalisation des variables numériques:")
scaler = StandardScaler()
X_train[important_numeric] = scaler.fit_transform(X_train[important_numeric])
X_test[important_numeric] = scaler.transform(X_test[important_numeric])
print(f"   ✓ {len(important_numeric)} variables normalisées")

# ============================================================================
# 6. RÉSUMÉ ET SAUVEGARDE
# ============================================================================
print("\n" + "="*80)
print("RÉSUMÉ FINAL")
print("="*80)

print(f"\n✅ DONNÉES PRÊTES POUR MODÉLISATION:")
print(f"   X_train shape: {X_train.shape}")
print(f"   y_train shape: {y_train.shape}")
print(f"   X_test shape: {X_test.shape}")
print(f"\n   Features finales: {len(important_numeric) + len(important_categorical)}")
print(f"   - Numériques: {len(important_numeric)} - {important_numeric}")
print(f"   - Catégorielles: {len(important_categorical)} - {important_categorical}")
print(f"\n   Distribution de la cible:")
print(y_train.value_counts())

# Sauvegarder les données préparées
X_train.to_csv('X_train_clean.csv', index=False)
y_train.to_csv('y_train_clean.csv', index=False)
X_test.to_csv('X_test_clean.csv', index=False)

print(f"\n💾 Données sauvegardées:")
print(f"   ✓ X_train_clean.csv")
print(f"   ✓ y_train_clean.csv")
print(f"   ✓ X_test_clean.csv")

print("\n" + "="*80)
print("✅ PRÉPARATION TERMINÉE!")
print("="*80)
