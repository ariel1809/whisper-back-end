import pandas as pd

def analyze_data_file(file_path):
    """Analyse dynamiquement un fichier CSV ou Excel et retourne une description structurée."""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Fichier non supporté : doit être CSV ou Excel.")

    analysis = {}

    # Structure basique
    analysis['shape'] = df.shape
    analysis['columns'] = df.columns.tolist()
    analysis['dtypes'] = df.dtypes.to_dict()

    # Statistiques descriptives
    analysis['describe'] = df.describe(include='all').to_dict()

    # Détection de problèmes
    analysis['missing_values'] = df.isnull().sum().to_dict()
    analysis['unique_values'] = {col: df[col].nunique() for col in df.columns}
    analysis['potential_target'] = None
    target_keywords = ['target', 'label', 'price', 'charges', 'class', 'output']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in target_keywords):
            analysis['potential_target'] = col
            break
    if not analysis['potential_target']:
        analysis['potential_target'] = df.columns[-1]  # Dernière colonne par défaut

    # Inférence du type de tâche ML
    target_col = analysis['potential_target']
    if pd.api.types.is_numeric_dtype(df[target_col]):
        analysis['task_type'] = 'Régression (cible numérique)'
    elif pd.api.types.is_categorical_dtype(df[target_col]) or pd.api.types.is_object_dtype(df[target_col]):
        analysis['task_type'] = 'Classification (cible catégorielle)'
    else:
        analysis['task_type'] = 'Non déterminé (vérifier manuellement)'

    # Suggestions d'agents supplémentaires
    analysis['additional_agents'] = []
    if any(val > 0 for val in analysis['missing_values'].values()):
        analysis['additional_agents'].append('Nettoyeur de Données (pour gérer valeurs manquantes)')
    if any('date' in col.lower() or 'time' in col.lower() for col in df.columns):
        analysis['additional_agents'].append('Agent Time-Series (pour données temporelles)')
    if len(df.columns) > 15:  # Seuil ajusté pour feature engineering
        analysis['additional_agents'].append('Agent Feature Engineering (pour sélection de features)')
    if df.shape[0] > 10000:  # Seuil pour gros datasets
        analysis['additional_agents'].append('Agent Optimisation (pour scaler le traitement)')

    # Formatage en string pour le prompt
    analysis_str = f"""
    Analyse des données :
    - Forme : {analysis['shape'][0]} lignes, {analysis['shape'][1]} colonnes
    - Colonnes : {analysis['columns']}
    - Types : {analysis['dtypes']}
    - Statistiques : {analysis['describe']}
    - Valeurs manquantes : {analysis['missing_values']}
    - Valeurs uniques : {analysis['unique_values']}
    - Cible potentielle : {analysis['potential_target']}
    - Type de tâche inféré : {analysis['task_type']}
    - Agents supplémentaires suggérés : {', '.join(analysis['additional_agents']) or 'Aucun'}
    """
    return analysis_str