import json
import logging
import warnings
import pandas as pd
from pathlib import Path

from pycaret.classification import setup as classification_setup, compare_models as classification_compare_models, \
    tune_model as classification_tune_model, pull as classification_pull, save_model as classification_save_model
from pycaret.regression import setup as regression_setup, compare_models as regression_compare_models, \
    tune_model as regression_tune_model, pull as regression_pull, save_model as regression_save_model

from config.settings import client, MODEL, DATA_PATH
from utils.tracing import trace_agent_call

warnings.filterwarnings('ignore')

# Configuration logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelisateurML:
    def __init__(self):
        """Initialise l'Agent Modelisateur ML avec PyCaret avancé."""
        self.model = MODEL
        self.prompt = (
            "Tu es l'Agent Modélisateur ML Expert, spécialiste en AutoML. Analyse les résultats de PyCaret et fournis un rapport complet :\n\n"
            "## 🎯 CONTEXTE ET OBJECTIF\n"
            "- Identifie clairement le type de problème (régression/classification) et son contexte business\n"
            "- Explique l'importance de la variable cible et le but de la modélisation\n\n"
            "## 📊 PERFORMANCES DU MODÈLE\n"
            "### Métriques Principales (selon le type) :\n"
            "- **Régression** : R², MAE, RMSE, MAPE - Interprète chaque métrique en termes business\n"
            "- **Classification** : Accuracy, Precision, Recall, F1, AUC - Explique l'impact de chaque métrique\n"
            "- Compare les performances avec des benchmarks du domaine\n\n"
            "## 🏆 MODÈLE RETENU ET JUSTIFICATION\n"
            "- Nom complet du modèle et algorithme sous-jacent\n"
            "- Pourquoi ce modèle a été sélectionné parmi les alternatives\n"
            "- Avantages spécifiques pour ce jeu de données\n"
            "- Complexité vs Performance (trade-off analysé)\n\n"
            "## ⚙️ HYPERPARAMÈTRES OPTIMISÉS\n"
            "- Liste les 5-8 hyperparamètres les plus importants\n"
            "- Explique l'impact de chaque réglage sur les performances\n"
            "- Mentionne les techniques d'optimisation utilisées\n\n"
            "## 📈 COMPARAISON AVEC AUTRES MODÈLES\n"
            "- Top 3 des modèles testés avec leurs forces/faiblesses\n"
            "- Gap de performance avec le modèle retenu\n"
            "- Modèles rejetés et raisons (overfitting, complexité, etc.)\n\n"
            "## 🚀 RECOMMANDATIONS POUR DÉPLOIEMENT\n"
            "### Aspects Techniques :\n"
            "- Charge de calcul et ressources nécessaires\n"
            "- Latence et throughput attendus\n"
            "- Maintenance et monitoring\n\n"
            "### Aspects Business :\n"
            "- Limites connues du modèle\n"
            "- Scénarios où le modèle peut échouer\n"
            "- Recommandations pour l'utilisation en production\n\n"
            "## 🔮 PERSPECTIVES D'AMÉLIORATION\n"
            "- Techniques avancées à explorer (feature engineering, ensembles)\n"
            "- Données supplémentaires qui pourraient booster les performances\n"
            "- Optimisations futures possibles\n\n"
            "Sois exhaustif, technique mais accessible. Utilise des exemples concrets et des analogies quand approprié. Structure avec des titres clairs et des points bullet."
        )
        self.best_model = None
        self.setup_config = None
        self.comparison_results = None
        self.problem_type = None

    def detect_problem_type(self, df, target_column):
        """Détection avancée du type de problème avec analyse de la distribution."""
        if target_column not in df.columns:
            raise ValueError(f"Colonne cible '{target_column}' non trouvée dans le dataset")

        unique_values = df[target_column].nunique()
        dtype = str(df[target_column].dtype)

        logger.info(f"Analyse de la variable cible: {unique_values} valeurs uniques, type: {dtype}")

        # Analyse pour classification binaire vs multi-classe vs régression
        if dtype in ["object", "category"]:
            if unique_values == 2:
                return "classification_binaire"
            else:
                return "classification_multiclasse"
        elif "int" in dtype or "float" in dtype:
            if unique_values <= 10:
                # Vérifier si c'est vraiment une classification (valeurs discrètes)
                unique_vals = df[target_column].dropna().unique()
                if all(val in [0, 1] for val in unique_vals):
                    return "classification_binaire"
                elif all(pd.Series(unique_vals).apply(lambda x: float(x).is_integer())):
                    return "classification_multiclasse"
                else:
                    return "regression"
            else:
                return "regression"
        else:
            # Fallback basé sur le nombre de valeurs uniques
            return "classification" if unique_values <= 10 else "regression"

    def get_optimal_models(self, problem_type):
        """Retourne la liste des modèles optimaux selon le type de problème."""
        if problem_type == "regression":
            return ['lr', 'lasso', 'ridge', 'rf', 'gbr', 'xgboost', 'lightgbm', 'catboost', 'svm']
        elif problem_type == "classification_binaire":
            return ['lr', 'rf', 'xgboost', 'lightgbm', 'catboost', 'ada', 'gbc', 'svm', 'knn']
        else:  # classification_multiclasse
            return ['lr', 'rf', 'xgboost', 'lightgbm', 'catboost', 'gbc', 'qda', 'lda']

    def setup_pycaret_environment(self, df, target_column, problem_type):
        """Configure l'environnement PyCaret avec des paramètres optimisés."""
        common_setup_params = {
            'data': df,
            'target': target_column,
            'session_id': 42,
            'verbose': False,
            'silent': True,
            'fold': 5,
            'n_jobs': -1,
            'html': False,
            'log_experiment': False,  # Désactivé pour éviter les erreurs
            'experiment_name': f"{problem_type}_{target_column}"
        }

        if problem_type == "regression":
            setup_params = {
                **common_setup_params,
                'normalize': True,
                'transformation': False,  # Simplifié pour éviter les erreurs
                'remove_multicollinearity': True,
                'multicollinearity_threshold': 0.9,
                'feature_selection': False,  # Désactivé pour stabilité
                'transform_target': False,  # Désactivé pour stabilité
                'combine_rare_levels': False  # Désactivé pour stabilité
            }
            logger.info("Configuration PyCaret pour la régression")
            setup_result = regression_setup(**setup_params)
        else:
            setup_params = {
                **common_setup_params,
                'normalize': True,
                'fix_imbalance': True,
                'remove_multicollinearity': True,
                'multicollinearity_threshold': 0.9,
                'feature_selection': False,  # Désactivé pour stabilité
                'combine_rare_levels': False  # Désactivé pour stabilité
            }
            logger.info("Configuration PyCaret pour la classification")
            setup_result = classification_setup(**setup_params)

        return setup_result

    def run_automl_pipeline(self, df, target_column, problem_type):
        """Exécute le pipeline AutoML complet avec PyCaret."""
        logger.info("Configuration de l'environnement PyCaret...")
        self.setup_config = self.setup_pycaret_environment(df, target_column, problem_type)

        # Sélection des modèles optimaux
        models_to_compare = self.get_optimal_models(problem_type)
        logger.info(f"Modèles à comparer : {models_to_compare}")

        try:
            # Comparaison des modèles
            if problem_type == "regression":
                best_base_model = regression_compare_models(
                    include=models_to_compare,
                    sort='R2',
                    n_select=1,
                    cross_validation=True,
                    budget_time=1  # 1 minute max pour la comparaison
                )
                self.comparison_results = regression_pull()

                # Optimisation fine du meilleur modèle
                if best_base_model is not None:
                    logger.info("Optimisation des hyperparamètres...")
                    self.best_model = regression_tune_model(
                        best_base_model,
                        optimize='R2',
                        n_iter=10,  # Réduit pour la stabilité
                        choose_better=True
                    )
                else:
                    raise ValueError("Aucun modèle valide trouvé lors de la comparaison")

            else:  # Classification
                sort_metric = 'Accuracy' if problem_type == "classification_multiclasse" else 'AUC'
                best_base_model = classification_compare_models(
                    include=models_to_compare,
                    sort=sort_metric,
                    n_select=1,
                    cross_validation=True,
                    budget_time=1
                )
                self.comparison_results = classification_pull()

                # Optimisation fine du meilleur modèle
                if best_base_model is not None:
                    logger.info("Optimisation des hyperparamètres...")
                    self.best_model = classification_tune_model(
                        best_base_model,
                        optimize=sort_metric,
                        n_iter=10,  # Réduit pour la stabilité
                        choose_better=True
                    )
                else:
                    raise ValueError("Aucun modèle valide trouvé lors de la comparaison")

            if self.best_model is not None:
                logger.info(f"Meilleur modèle sélectionné: {type(self.best_model).__name__}")
            return self.best_model

        except Exception as e:
            logger.error(f"Erreur lors de l'AutoML: {str(e)}")
            # Fallback: utiliser le premier modèle de la comparaison sans tuning
            if self.comparison_results is not None and not self.comparison_results.empty:
                logger.info("Utilisation du meilleur modèle sans optimisation...")
                if problem_type == "regression":
                    self.best_model = regression_compare_models(
                        include=[self.comparison_results.iloc[0]['Model']],
                        n_select=1
                    )
                else:
                    self.best_model = classification_compare_models(
                        include=[self.comparison_results.iloc[0]['Model']],
                        n_select=1
                    )
                return self.best_model
            else:
                raise

    def generate_model_report(self, df, target_column, problem_type, best_model, comparison_df):
        """Génère un rapport détaillé pour l'analyse par le LLM."""
        if comparison_df is None or comparison_df.empty:
            return "Aucun résultat de comparaison disponible"

        # Analyse des performances
        top_models = comparison_df.head(5).copy()
        best_model_name = type(best_model).__name__ if best_model is not None else "Non déterminé"

        # Trouver la ligne du meilleur modèle dans la comparaison
        best_model_row = top_models[top_models['Model'].str.contains(best_model_name, case=False, na=False)]
        if len(best_model_row) == 0:
            best_model_performance = top_models.iloc[0]
        else:
            best_model_performance = best_model_row.iloc[0]

        # Préparation du rapport structuré
        report = f"""
# 🚀 RAPPORT AUTOML - PYCARET

## 📋 INFORMATIONS GÉNÉRALES
- **Type de problème**: {problem_type.upper()}
- **Variable cible**: {target_column}
- **Taille du dataset**: {df.shape[0]:,} lignes, {df.shape[1]} colonnes
- **Modèle retenu**: {best_model_name}
- **Distribution cible**: {dict(df[target_column].value_counts().head())}

## 🏆 PERFORMANCES DÉTAILLÉES
### Meilleur modèle: {best_model_name}
"""

        # Métriques selon le type de problème
        if problem_type == "regression":
            metrics = ['R2', 'MAE', 'RMSE', 'MSE']
            for metric in metrics:
                if metric in best_model_performance:
                    report += f"- **{metric}**: {best_model_performance[metric]:.4f}\n"
        else:
            metrics = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1']
            for metric in metrics:
                if metric in best_model_performance:
                    report += f"- **{metric}**: {best_model_performance[metric]:.4f}\n"

        report += f"""
## 📊 COMPARAISON DES MODÈLES
**Top 5 des modèles testés**:
"""

        # Sélection des colonnes pertinentes pour l'affichage
        display_columns = ['Model']
        if problem_type == "regression":
            display_columns.extend(['R2', 'MAE', 'RMSE'])
        else:
            display_columns.extend(['Accuracy', 'AUC', 'Recall'])

        available_columns = [col for col in display_columns if col in top_models.columns]

        # Conversion en markdown
        try:
            report += top_models[available_columns].to_markdown(index=False)
        except:
            # Fallback si markdown échoue
            report += "\n" + top_models[available_columns].to_string(index=False)

        if best_model is not None:
            report += f"""
## ⚙️ HYPERPARAMÈTRES OPTIMISÉS
**Paramètres clés du modèle {best_model_name}**:
```python
{self._format_key_hyperparameters(best_model.get_params())}"""
            return report

    def _format_key_hyperparameters(self, params):
        """Formate les hyperparamètres les plus importants."""

        key_params = {}
        # Filtre les paramètres les plus significatifs
        important_keywords = ['alpha', 'lambda', 'learning', 'n_estimators', 'max_depth',
                              'min_samples', 'C', 'kernel', 'random_state', 'max_features',
                              'subsample', 'colsample', 'reg_alpha', 'reg_lambda']

        for key, value in params.items():
            if any(term in key.lower() for term in important_keywords):
                key_params[key] = value

        # Limite à 8 paramètres maximum et formatage
        formatted_params = []
        for k, v in list(key_params.items())[:8]:
            if isinstance(v, (int, float, str)):
                formatted_params.append(f"{k}: {v}")
            else:
                formatted_params.append(f"{k}: {type(v).__name__}")

        return "\n".join(formatted_params) if formatted_params else "Paramètres par défaut"

    def _assess_model_complexity(self, model_name):
        """Évalue la complexité du modèle."""

        if model_name is None:
            return "Non déterminée"
        model_name_lower = str(model_name).lower()
        complex_models = ['xgboost', 'lightgbm', 'catboost', 'randomforest', 'gradientboosting']
        medium_models = ['adaboost', 'extratrees', 'gaussianprocess']
        simple_models = ['linear', 'logistic', 'ridge', 'lasso', 'lda', 'qda', 'naivebayes']

        if any(model in model_name_lower for model in complex_models):
            return "Élevée (modèle ensemble/boosting)"
        elif any(model in model_name_lower for model in medium_models):
            return "Moyenne"
        else:
            return "Faible (modèle linéaire/statistique)"

    def _assess_interpretability(self, model_name):
        """Évalue l'interprétabilité du modèle."""

        if model_name is None:
            return "Non déterminée"
        model_name_lower = str(model_name).lower()
        interpretable_models = ['linear', 'logistic', 'ridge', 'lasso', 'lda', 'qda', 'decisiontree']
        medium_models = ['randomforest', 'extratrees', 'adaboost']

        if any(model in model_name_lower for model in interpretable_models):
            return "Élevée (coefficients interprétables)"
        elif any(model in model_name_lower for model in medium_models):
            return "Moyenne (importance des features disponible)"
        else:
            return "Faible (boosting complexe, interprétation limitée)"

    def _assess_robustness(self, performance, problem_type):
        """Évalue la robustesse du modèle basé sur les métriques."""

        if problem_type == "regression":
            r2 = performance.get('R2', 0)
            if r2 > 0.8:
                return "Excellente"
            elif r2 > 0.6:
                return "Bonne"
            else:
                return "Modérée"
        else:
            accuracy = performance.get('Accuracy', 0)
            if accuracy > 0.9:
                return "Excellente"
            elif accuracy > 0.7:
                return "Bonne"
            else:
                return "Modérée"

    def _calculate_performance_gap(self, top_models, best_performance, problem_type):
        """Calcule l'écart de performance avec le second meilleur modèle."""

        if len(top_models) < 2:
            return "Données insuffisantes pour comparaison"
        if problem_type == "regression":
            metric = 'R2'
        else:
            metric = 'Accuracy'

        if metric in top_models.columns and metric in best_performance:
            best_score = best_performance[metric]
            second_best = top_models.iloc[1][metric]
            gap = best_score - second_best
            return f"+{gap:.4f} par rapport au second meilleur"
        return "Métrique non disponible"

    def save_model_artifacts(self, target_column, problem_type):
        """Sauvegarde le modèle et les artefacts."""

        if self.best_model is not None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        model_filename = f"models/{problem_type}{target_column}{timestamp}"
        # Création du dossier models
        Path("models").mkdir(exist_ok=True)

        try:
            # Sauvegarde du modèle
            if problem_type == "regression":
                regression_save_model(self.best_model, model_filename)
            else:
                classification_save_model(self.best_model, model_filename)

            # Sauvegarde des résultats de comparaison
            if self.comparison_results is not None:
                comparison_path = f"{model_filename}_comparison.csv"
                self.comparison_results.to_csv(comparison_path, index=False)

            # Sauvegarde des métadonnées
            metadata = {
                'timestamp': timestamp,
                'problem_type': problem_type,
                'target_column': target_column,
                'best_model': type(self.best_model).__name__,
                'model_path': f"{model_filename}.pkl"
            }

            metadata_path = f"{model_filename}_metadata.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            logger.info(f"Modèle sauvegardé: {model_filename}.pkl")
            if self.comparison_results is not None:
                logger.info(f"Comparaison sauvegardée: {comparison_path}")
            logger.info(f"Métadonnées sauvegardées: {metadata_path}")

        except Exception as e:
            logger.error(f"Erreur lors de la sauvegarde: {str(e)}")

    def run(self, target_column, validation_result, context=None):
        """Exécute le pipeline AutoML complet et génère un rapport expert."""

        input_data = f"Entraîne un modèle pour prédire {target_column} avec validation : {validation_result}" + (
            f". Contexte : {context}" if context else "")
        try:
            if "Erreur" in validation_result:
                raise ValueError(f"Validation échouée : {validation_result}")

            # Chargement des données
            logger.info(f"Chargement des données depuis {DATA_PATH}")
            df = pd.read_csv(DATA_PATH)

            if target_column not in df.columns:
                available_columns = ", ".join(df.columns.tolist())
                raise ValueError(
                    f"Colonne cible '{target_column}' non trouvée. Colonnes disponibles: {available_columns}")

            # Détection du type de problème
            self.problem_type = self.detect_problem_type(df, target_column)
            logger.info(f"Début de l'AutoML pour {self.problem_type} - Cible: {target_column}")

            # Exécution du pipeline AutoML
            best_model = self.run_automl_pipeline(df, target_column, self.problem_type)

            # Génération du rapport technique
            model_report = self.generate_model_report(
                df, target_column, self.problem_type, best_model, self.comparison_results
            )

            # Analyse par le LLM
            messages = [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": f"Résultats détaillés de l'AutoML :\n{model_report}"}
            ]

            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2000,
                temperature=0.1
            )
            result = completion.choices[0].message.content

            # Sauvegarde des artefacts
            self.save_model_artifacts(target_column, self.problem_type)

            trace_agent_call("modelisateur_ml", input_data, result)
            logger.info("AutoML terminé avec succès")
            return result

        except Exception as e:
            error_message = f"Erreur lors de l'entraînement AutoML : {str(e)}"
            logger.error(error_message)
            trace_agent_call("modelisateur_ml", input_data, error_message)
            return error_message

    def get_model_info(self):
        """Retourne les informations du modèle entraîné pour les autres agents."""

        if self.best_model is None:
            return {"status": "Aucun modèle entraîné"}
        performance = {}
        if self.comparison_results is not None and not self.comparison_results.empty:
            best_row = self.comparison_results.iloc[0]
            performance = best_row.to_dict()

        return {
            "status": "Modèle entraîné",
            "problem_type": self.problem_type,
            "model_name": type(self.best_model).__name__,
            "model_performance": performance
        }

modelisateur = ModelisateurML()