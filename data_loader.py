import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def carica_e_prepara_dati(file_path):
    print("--- 1. CARICAMENTO E PULIZIA DATI ---")
    # Caricamento
    df = pd.read_csv(file_path)
    df = df.fillna('None')

    # Pulizia
    df.drop_duplicates(inplace=True)
    df.drop(338, inplace=True, errors='ignore') # Rimozione riga contraddittoria
    df = df.reset_index(drop=True)
    
    print(f"Dataset pulito. Dimensione: {df.shape}")
    
    # Encoding
    df_int = df.copy()
    map_prediction = {'Contains': 1, 'Does not contain': 0}
    df_int['Prediction'] = df_int['Prediction'].map(map_prediction)

    label_encoder = LabelEncoder()
    cols_to_encode = ['Food Product','Main Ingredient','Sweetener','Fat/Oil','Seasoning','Allergens']
    for col in cols_to_encode:
        df_int[col] = label_encoder.fit_transform(df_int[col].astype(str))

    # Split
    features = df_int.drop('Prediction', axis=1)
    target = df_int['Prediction']
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)

    return df, df_int, X_train, X_test, y_train, y_test, features, target