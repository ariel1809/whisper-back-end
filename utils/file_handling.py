import pandas as pd
from config.settings import DATA_PATH

def upload_and_validate_data(file_path: str) -> str:
    """
    Valide et prépare un fichier CSV ou Excel en le convertissant en CSV temporaire.
    Retourne un statut clair sur le succès ou l'erreur.
    """
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Fichier non supporté : doit être CSV, XLSX ou XLS.")

        # Vérifier que df est bien un DataFrame
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Le fichier n'a pas pu être chargé correctement en DataFrame.")

        # Convertir en CSV temporaire
        df.to_csv(DATA_PATH, index=False)
        return f"Données validées : {df.shape[0]} lignes, {df.shape[1]} colonnes."

    except FileNotFoundError:
        return f"Erreur : Fichier {file_path} non trouvé."
    except pd.errors.EmptyDataError:
        return f"Erreur : Fichier {file_path} est vide ou corrompu."
    except ValueError as ve:
        return f"Erreur : {str(ve)}"
    except Exception as e:
        return f"Erreur inattendue : {str(e)}"