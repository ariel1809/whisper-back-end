import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import client, MODEL, DATA_PATH
from utils.tracing import trace_agent_call

# Configuration du logging et du style
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger.__name__
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class AnalysteExploratoire:
    def __init__(self):
        """Initialise l'Agent Analyste Exploratoire avec capacités étendues."""
        self.model = MODEL
        self.prompt = (
            "Tu es l'Agent Analyste Exploratoire Expert. Tu dois fournir une analyse exploratoire complète (EDA) incluant :\n"
            "1. 📊 **Aperçu général** du dataset et de sa structure\n"
            "2. 🔍 **Analyse de qualité** approfondie des données\n"
            "3. 📈 **Statistiques descriptives** détaillées par type de variable\n"
            "4. 🎯 **Détection des patterns** et corrélations importantes\n"
            "5. ⚠️ **Identification des anomalies** et outliers\n"
            "6. 📉 **Analyses multivariées** et relations entre variables\n"
            "7. 💡 **Insights business** et recommandations pour la modélisation\n"
            "8. 🎨 **Synthèse visuelle** des principales découvertes\n\n"
            "Sois exhaustif, technique mais pédagogique. Structure ton analyse avec des sections claires."
        )
        self.current_data = None
        self.visualizations = []

    def load_and_validate_data(self, validation_result):
        """Charge et valide les données basé sur le résultat de validation."""
        if "Erreur" in validation_result:
            raise ValueError(f"Validation échouée : {validation_result}")

        df = pd.read_csv(DATA_PATH)
        self.current_data = df
        return df

    def generate_comprehensive_stats(self, df):
        """Génère des statistiques descriptives complètes."""
        stats_summary = {
            'general': {
                'shape': df.shape,
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 ** 2,
                'data_types': df.dtypes.value_counts().to_dict()
            },
            'numeric': {},
            'categorical': {},
            'quality': {
                'missing_values': df.isnull().sum().to_dict(),
                'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
                'duplicate_rows': df.duplicated().sum(),
                'infinite_values': np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
            }
        }

        # Statistiques numériques détaillées
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            stats_summary['numeric'][col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'q1': df[col].quantile(0.25),
                'q3': df[col].quantile(0.75),
                'skewness': df[col].skew(),
                'kurtosis': df[col].kurtosis(),
                'zeros': (df[col] == 0).sum(),
                'outliers_iqr': self.detect_outliers_iqr(df[col])
            }

        # Statistiques catégorielles détaillées
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            value_counts = df[col].value_counts()
            stats_summary['categorical'][col] = {
                'unique_count': df[col].nunique(),
                'most_frequent': value_counts.index[0] if len(value_counts) > 0 else None,
                'most_frequent_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                'least_frequent': value_counts.index[-1] if len(value_counts) > 0 else None,
                'least_frequent_count': value_counts.iloc[-1] if len(value_counts) > 0 else 0,
                'entropy': self.calculate_entropy(value_counts)
            }

        return stats_summary

    def detect_outliers_iqr(self, series):
        """Détecte les outliers using IQR method."""
        if series.dtype in [np.number]:
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = series[(series < lower_bound) | (series > upper_bound)]
            return len(outliers)
        return 0

    def calculate_entropy(self, value_counts):
        """Calcule l'entropie pour mesurer la diversité des catégories."""
        proportions = value_counts / value_counts.sum()
        return -np.sum(proportions * np.log2(proportions))

    def create_correlation_analysis(self, df):
        """Analyse les corrélations entre variables."""
        numeric_df = df.select_dtypes(include=[np.number])

        if len(numeric_df.columns) > 1:
            correlation_matrix = numeric_df.corr()

            # Trouver les corrélations fortes
            strong_correlations = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i + 1, len(correlation_matrix.columns)):
                    corr = correlation_matrix.iloc[i, j]
                    if abs(corr) > 0.7:
                        strong_correlations.append({
                            'var1': correlation_matrix.columns[i],
                            'var2': correlation_matrix.columns[j],
                            'correlation': corr
                        })

            return {
                'matrix': correlation_matrix,
                'strong_correlations': strong_correlations,
                'highly_correlated_pairs': strong_correlations
            }
        return None

    def generate_visualizations(self, df, stats_summary):
        """Génère des visualisations complètes pour l'EDA."""
        vis_paths = []

        # 1. Heatmap de corrélation
        if len(df.select_dtypes(include=[np.number]).columns) > 1:
            fig = plt.figure(figsize=(12, 10))
            correlation_matrix = df.select_dtypes(include=[np.number]).corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                        square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
            plt.title('Matrice de Corrélation', fontsize=16, fontweight='bold')
            plt.tight_layout()
            vis_paths.append(self.save_visualization('correlation_heatmap'))
            plt.close()

        # 2. Distribution des variables numériques
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            n_cols = min(3, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

            for i, col in enumerate(numeric_cols):
                if i < len(axes):
                    df[col].hist(bins=30, ax=axes[i], alpha=0.7)
                    axes[i].set_title(f'Distribution de {col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Fréquence')

            # Cacher les axes vides
            for i in range(len(numeric_cols), len(axes)):
                axes[i].set_visible(False)

            plt.tight_layout()
            vis_paths.append(self.save_visualization('numeric_distributions'))
            plt.close()

        # 3. Boxplots pour détection d'outliers
        if len(numeric_cols) > 0:
            fig, axes = plt.subplots(1, min(3, len(numeric_cols)), figsize=(15, 6))
            if len(numeric_cols) == 1:
                axes = [axes]

            for i, col in enumerate(numeric_cols[:3]):  # Limiter aux 3 premières
                df.boxplot(column=col, ax=axes[i] if len(numeric_cols) > 1 else axes)
                axes[i].set_title(f'Boxplot de {col}')

            plt.tight_layout()
            vis_paths.append(self.save_visualization('boxplots_outliers'))
            plt.close()

        # 4. Analyse des valeurs manquantes
        missing_data = pd.DataFrame({
            'column': df.columns,
            'missing_count': df.isnull().sum(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2)
        }).sort_values('missing_percentage', ascending=False)

        fig = plt.figure(figsize=(10, 6))
        plt.barh(missing_data['column'], missing_data['missing_percentage'])
        plt.xlabel('Pourcentage de valeurs manquantes (%)')
        plt.title('Analyse des Valeurs Manquantes par Colonne')
        plt.tight_layout()
        vis_paths.append(self.save_visualization('missing_values_analysis'))
        plt.close()

        return vis_paths

    def save_visualization(self, name):
        """Sauvegarde une visualisation et retourne le chemin."""
        vis_path = f"visualizations/{name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.png"
        Path("visualizations").mkdir(exist_ok=True)
        plt.savefig(vis_path, dpi=300, bbox_inches='tight')
        return vis_path

    def generate_eda_report(self, df, stats_summary, correlation_analysis, vis_paths):
        """Génère un rapport EDA complet structuré."""

        report = f"""
# 🎯 RAPPORT D'ANALYSE EXPLORATOIRE COMPLÈTE

## 📊 APERÇU GÉNÉRAL
- **Dataset**: {stats_summary['general']['shape'][0]:,} lignes × {stats_summary['general']['shape'][1]} colonnes
- **Usage mémoire**: {stats_summary['general']['memory_usage_mb']:.2f} MB
- **Types de données**: {', '.join([f'{count} {dtype}' for dtype, count in stats_summary['general']['data_types'].items()])}

## 🔍 QUALITÉ DES DONNÉES
- **Valeurs manquantes totales**: {sum(stats_summary['quality']['missing_values'].values()):,}
- **Taux de complétude**: {(1 - sum(stats_summary['quality']['missing_values'].values()) / (df.shape[0] * df.shape[1])) * 100:.1f}%
- **Lignes dupliquées**: {stats_summary['quality']['duplicate_rows']:,}
- **Valeurs infinies**: {stats_summary['quality']['infinite_values']:,}

## 📈 STATISTIQUES NUMÉRIQUES DÉTAILLÉES
"""

        for col, stats in stats_summary['numeric'].items():
            report += f"\n### {col}\n"
            report += f"- **Moyenne**: {stats['mean']:.2f} | **Médiane**: {stats['median']:.2f}\n"
            report += f"- **Écart-type**: {stats['std']:.2f} | **Plage**: [{stats['min']:.2f}, {stats['max']:.2f}]\n"
            report += f"- **Skewness**: {stats['skewness']:.2f} | **Outliers (IQR)**: {stats['outliers_iqr']}\n"

        if stats_summary['categorical']:
            report += "\n## 📋 STATISTIQUES CATÉGORIELLES\n"
            for col, stats in stats_summary['categorical'].items():
                report += f"\n### {col}\n"
                report += f"- **Catégories uniques**: {stats['unique_count']}\n"
                report += f"- **Catégorie majoritaire**: {stats['most_frequent']} ({stats['most_frequent_count']} occurrences)\n"
                report += f"- **Entropie**: {stats['entropy']:.2f}\n"

        if correlation_analysis and correlation_analysis['strong_correlations']:
            report += "\n## 🔗 CORRÉLATIONS FORTES DÉTECTÉES\n"
            for corr in correlation_analysis['strong_correlations']:
                report += f"- **{corr['var1']}** ↔ **{corr['var2']}**: {corr['correlation']:.3f}\n"

        # Insights et recommandations
        report += "\n## 💡 INSIGHTS ET RECOMMANDATIONS\n"

        # Recommandations basées sur l'analyse
        high_missing_cols = [col for col, perc in stats_summary['quality']['missing_percentage'].items() if perc > 30]
        if high_missing_cols:
            report += f"- ⚠️ **Colonnes avec +30% de valeurs manquantes**: {', '.join(high_missing_cols)}\n"

        high_skew_cols = [col for col, stats in stats_summary['numeric'].items() if abs(stats['skewness']) > 2]
        if high_skew_cols:
            report += f"- 📉 **Variables numériques très asymétriques**: {', '.join(high_skew_cols)}\n"

        many_outliers_cols = [col for col, stats in stats_summary['numeric'].items() if
                              stats['outliers_iqr'] > len(df) * 0.05]
        if many_outliers_cols:
            report += f" - ⚠️ **Variables avec nombreux outliers**: {', '.join(many_outliers_cols)}\n"

        report += f"\n## 🎨 VISUALISATIONS GÉNÉRÉES\n"
        report += f"- {len(vis_paths)} graphiques créés et sauvegardés dans le dossier 'visualizations/'\n"

        return report

    def run(self, validation_result, context=None):
        """Exécute l'analyse exploratoire complète."""
        input_data = f"Analyse EDA de {DATA_PATH} avec validation : {validation_result}" + (
            f". Contexte : {context}" if context else "")

        try:
            # Chargement et validation des données
            df = self.load_and_validate_data(validation_result)

            # Analyse statistique complète
            stats_summary = self.generate_comprehensive_stats(df)

            # Analyse de corrélation
            correlation_analysis = self.create_correlation_analysis(df)

            # Génération des visualisations
            vis_paths = self.generate_visualizations(df, stats_summary)

            # Création du rapport structuré
            eda_report = self.generate_eda_report(df, stats_summary, correlation_analysis, vis_paths)

            # Génération de l'analyse par l'agent LLM
            messages = [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": f"Rapport d'analyse exploratoire :\n{eda_report}"}
            ]

            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2500,
                temperature=0.2
            )

            result = completion.choices[0].message.content
            trace_agent_call("analyste_exploratoire", input_data, result)

            # Sauvegarde du rapport détaillé
            self.save_detailed_report(eda_report, vis_paths)

            return result

        except Exception as e:
            error_message = f"Erreur lors de l'analyse exploratoire : {str(e)}"
            logger.error(error_message)
            trace_agent_call("analyste_exploratoire", input_data, error_message)
            return error_message

    def save_detailed_report(self, eda_report, vis_paths):
        """Sauvegarde le rapport détaillé pour le chef de projet."""
        report_data = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'report_content': eda_report,
            'visualizations': vis_paths,
            'data_shape': self.current_data.shape if self.current_data is not None else None
        }

        report_path = f"reports/eda_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        Path("reports").mkdir(exist_ok=True)

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Rapport EDA sauvegardé: {report_path}")

    def get_key_insights(self):
        """Retourne les insights clés pour le chef de projet."""
        if self.current_data is None:
            return "Aucune donnée analysée"

        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        categorical_cols = self.current_data.select_dtypes(include=['object', 'category']).columns

        insights = {
            'data_quality': {
                'completeness_rate': (1 - self.current_data.isnull().sum().sum() / (
                            self.current_data.shape[0] * self.current_data.shape[1])) * 100,
                'duplicate_rate': (self.current_data.duplicated().sum() / len(self.current_data)) * 100
            },
            'variable_types': {
                'numeric_count': len(numeric_cols),
                'categorical_count': len(categorical_cols)
            },
            'potential_issues': []
        }

        return insights


analyste = AnalysteExploratoire()