import logging
import pandas as pd
import numpy as np
from pathlib import Path

from config.settings import client, MODEL
from utils.tracing import trace_agent_call

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IngenieurDonnees:
    def __init__(self):
        """Initialise l'Agent Ingénieur Données avec capacités étendues."""
        self.model = MODEL
        self.prompt = (
            "Tu es l'Agent Ingénieur Données Expert. Tu es responsable de la qualité, intégrité et préparation des données. "
            "Tu dois fournir une analyse rapide incluant :\n"
            "1. 📊 **Statistiques basiques** (shape, types de données)\n"
            "2. 🔍 **Vérification rapide** (valeurs manquantes, doublons)\n"
            "3. ✅ **Validation technique** du fichier\n"
            "Sois concis et technique."
        )
        self.current_data = None
        self.data_profile = None

    def load_data(self, file_path):
        """Charge les données depuis un fichier."""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"Fichier non trouvé: {file_path}")

            if file_path.suffix == '.csv':
                df = pd.read_csv(file_path)
            elif file_path.suffix in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"Format de fichier non supporté: {file_path.suffix}")

            self.current_data = df
            logger.info(f"✅ Données chargées: {df.shape[0]} lignes, {df.shape[1]} colonnes")
            return df

        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement: {str(e)}")
            raise

    def quick_validation(self, df):
        """Validation rapide du fichier sans analyse approfondie."""
        try:
            profile = {
                'shape': df.shape,
                'columns': df.columns.tolist(),
                'data_types': df.dtypes.to_dict(),
                'missing_values': df.isnull().sum().sum(),
                'duplicates': df.duplicated().sum(),
                'memory_usage': df.memory_usage(deep=True).sum() / 1024 ** 2
            }
            return profile
        except Exception as e:
            logger.error(f"❌ Erreur lors de la validation rapide: {str(e)}")
            return {}

    def run(self, file_path, context=None):
        """
        Méthode principale pour valider rapidement le fichier.

        Args:
            file_path (str): Chemin vers le fichier de données
            context (str, optional): Contexte supplémentaire pour l'analyse

        Returns:
            str: Rapport de validation rapide
        """
        input_data = f"Validation rapide du fichier: {file_path}" + (f" | Contexte: {context}" if context else "")

        try:
            logger.info(f"🔍 Début de la validation rapide: {file_path}")

            # Chargement des données
            df = self.load_data(file_path)

            # Validation rapide
            profile = self.quick_validation(df)

            # Génération du rapport rapide
            validation_report = f"""
# 📋 RAPPORT DE VALIDATION RAPIDE

## 📊 Informations Générales
- **Fichier**: {Path(file_path).name}
- **Dimensions**: {profile['shape'][0]:,} lignes × {profile['shape'][1]} colonnes
- **Usage mémoire**: {profile['memory_usage']:.2f} MB

## 🏷️ Structure des Données
- **Colonnes**: {', '.join(profile['columns'])}
- **Types de données**: {len([dtype for dtype in profile['data_types'].values() if 'object' in str(dtype)])} catégorielles, {len([dtype for dtype in profile['data_types'].values() if 'int' in str(dtype) or 'float' in str(dtype)])} numériques

## ✅ Vérifications Techniques
- **Valeurs manquantes**: {profile['missing_values']} total
- **Lignes dupliquées**: {profile['duplicates']}
- **Statut**: ✅ Fichier valide pour analyse

## 🎯 Prochaines Étapes
Le fichier est maintenant prêt pour l'analyse. Vous pouvez poser des questions dans le chat pour :
- Analyser les données exploratoires
- Entraîner des modèles de machine learning
- Obtenir des insights business
"""

            logger.info("✅ Validation rapide terminée avec succès")
            trace_agent_call("ingenieur_donnees", input_data, validation_report)

            return validation_report

        except Exception as e:
            error_message = f"❌ Erreur lors de la validation: {str(e)}"
            logger.error(error_message)
            trace_agent_call("ingenieur_donnees", input_data, error_message)
            return error_message

    def get_data_info(self):
        """Retourne des informations basiques sur les données chargées."""
        if self.current_data is None:
            return {"status": "Aucune donnée chargée"}

        return {
            "status": "Données chargées",
            "shape": self.current_data.shape,
            "columns": self.current_data.columns.tolist(),
            "data_types": self.current_data.dtypes.to_dict()
        }


# Instance de l'agent
ingenieur = IngenieurDonnees()