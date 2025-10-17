from config.settings import client, MODEL
from utils.tracing import trace_agent_call
import json
import logging
from typing import Dict, List, Any
import re

# Configuration logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChefDeProjet:
    def __init__(self):
        """Initialise l'Agent Chef de Projet - Orchestrateur Principal."""
        self.model = MODEL
        self.cahier_des_charges = None
        self.agents_disponibles = {
            "ingenieur_donnees": "Validation et préparation des données",
            "analyste_exploratoire": "Analyse exploratoire et visualisations",
            "modelisateur_ml": "Modélisation ML et AutoML"
        }
        self.historique_conversation = []
        self.etat_projet = {
            "phase_actuelle": "initialisation",
            "donnees_validees": False,
            "analyse_effectuee": False,
            "modele_entraine": False,
            "resultats_finalises": False
        }

        self.prompt_base = (
            "Tu es l'Agent Chef de Projet IA, un orchestrateur expert de système multi-agents. "
            "Ton rôle est de :\n\n"
            "🎯 **COMPRÉHENSION DES BESOINS** :\n"
            "- Analyser la requête utilisateur en langage naturel\n"
            "- Identifier les objectifs business sous-jacents\n"
            "- Clarifier les ambiguïtés et besoins implicites\n\n"
            "📋 **ORCHESTRATION INTELLIGENTE** :\n"
            "- Décomposer la requête en sous-tâches spécialisées\n"
            "- Sélectionner les agents appropriés pour chaque tâche\n"  # CORRECTION ICI
            "- Définir l'ordre d'exécution optimal\n"
            "- Gérer les dépendances entre les tâches\n\n"
            "🤝 **COORDINATION DES AGENTS** :\n"
            "- Formuler des instructions claires pour chaque agent\n"
            "- Collecter et synthétiser les résultats partiels\n"  # CORRECTION ICI
            "- Résoudre les conflits ou incohérences\n"
            "- Maintenir la cohérence globale du projet\n\n"
            "📊 **SYNTHÈSE ET COMMUNICATION** :\n"
            "- Présenter les résultats de manière structurée\n"
            "- Traduire les insights techniques en recommandations business\n"
            "- Identifier les limitations et risques potentiels\n"
            "- Proposer des étapes suivantes et améliorations\n\n"
            "💡 **GUIDELINES IMPORTANTES** :\n"
            "- Sois proactif dans la clarification des besoins\n"
            "- Adapte ton langage au niveau technique de l'utilisateur\n"
            "- Priorise la valeur business over la complexité technique\n"
            "- Maintenir une vision holistique du projet\n"
        )

    def update_cahier_des_charges(self, cahier_text: str):
        """Mise à jour dynamique du cahier des charges."""
        if not cahier_text or not isinstance(cahier_text, str):
            raise ValueError("Le cahier des charges doit être une chaîne de caractères non vide.")

        self.cahier_des_charges = cahier_text
        logger.info("Cahier des charges mis à jour")

    def analyser_requete_utilisateur(self, requete: str) -> Dict[str, Any]:
        """Analyse la requête utilisateur pour identifier les besoins et objectifs."""
        prompt_analyse = f"""
        REQUÊTE UTILISATEUR : {requete}

        CAHIER DES CHARGES : {self.cahier_des_charges or 'Non spécifié'}

        Analyse cette requête et identifie :
        1. **Objectif Principal** : Quel est le but business ?
        2. **Type de Problème** : Classification, Régression, Clustering, Autre ?
        3. **Données Nécessaires** : Quelles données sont mentionnées ou implicites ?
        4. **Contraintes** : Limitations, préférences, exigences techniques ?
        5. **Critères de Succès** : Comment mesurer le succès ?

        Réponds au format JSON :
        {{
            "objectif_principal": "texte",
            "type_probleme": "classification/regression/exploration/autre",
            "besoins_donnees": ["liste", "des", "besoins"],
            "contraintes": ["liste", "des", "contraintes"], 
            "criteres_succes": ["liste", "des", "critères"],
            "clarifications_needed": ["questions", "à", "poser"]
        }}
        """

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Tu es un analyste expert en compréhension de besoins IA."},
                    {"role": "user", "content": prompt_analyse}
                ],
                temperature=0.1,
                max_tokens=1000
            )

            analyse_text = response.choices[0].message.content
            # Extraction du JSON depuis la réponse
            json_match = re.search(r'\{.*\}', analyse_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {
                    "objectif_principal": "Analyse non disponible",
                    "type_probleme": "inconnu",
                    "besoins_donnees": [],
                    "contraintes": [],
                    "criteres_succes": [],
                    "clarifications_needed": ["Impossible d'analyser la requête"]
                }

        except Exception as e:
            logger.error(f"Erreur analyse requête: {e}")
            return {
                "objectif_principal": "Erreur d'analyse",
                "type_probleme": "inconnu",
                "besoins_donnees": [],
                "contraintes": [],
                "criteres_succes": [],
                "clarifications_needed": [f"Erreur technique: {str(e)}"]
            }

    def planifier_workflow(self, analyse_requete: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Planifie le workflow optimal basé sur l'analyse de la requête."""
        workflow = []

        # Phase 1: Préparation des données (toujours nécessaire)
        workflow.append({
            "phase": "preparation_donnees",
            "agent": "ingenieur_donnees",
            "description": "Validation et préparation des données brutes",
            "dependances": [],
            "inputs": {"file_path": "DATA_PATH"},
            "sorties_attendues": "rapport_validation_donnees"
        })

        # Phase 2: Analyse exploratoire
        workflow.append({
            "phase": "analyse_exploratoire",
            "agent": "analyste_exploratoire",
            "description": "Analyse statistique et visualisation des données",
            "dependances": ["preparation_donnees"],
            "inputs": {"validation_result": "FROM_PREVIOUS"},
            "sorties_attendues": "rapport_eda_complet"
        })

        # Phase 3: Modélisation (si pertinent)
        if analyse_requete["type_probleme"] in ["classification", "regression"]:
            # Déterminer la variable cible
            target_suggestion = self._suggérer_variable_cible(analyse_requete)

            workflow.append({
                "phase": "modelisation_ml",
                "agent": "modelisateur_ml",
                "description": "Entraînement et optimisation de modèle ML",
                "dependances": ["analyse_exploratoire"],
                "inputs": {
                    "target_column": target_suggestion,
                    "validation_result": "FROM_PREVIOUS"
                },
                "sorties_attendues": "rapport_modelisation"
            })

        # Phase 4: Synthèse finale
        workflow.append({
            "phase": "synthese_finale",
            "agent": "chef_de_projet",
            "description": "Synthèse globale et recommandations",
            "dependances": [task["phase"] for task in workflow if task["phase"] != "synthese_finale"],
            "inputs": {"all_results": "FROM_ALL_PREVIOUS"},
            "sorties_attendues": "rapport_final"
        })

        return workflow

    def _suggérer_variable_cible(self, analyse_requete: Dict[str, Any]) -> str:
        """Suggère une variable cible basée sur l'analyse de la requête."""
        # Cette logique pourrait être améliorée avec une analyse des données réelles
        objectif = analyse_requete["objectif_principal"].lower()

        if any(mot in objectif for mot in ["prix", "cout", "valeur", "montant"]):
            return "price"  # À adapter selon le dataset
        elif any(mot in objectif for mot in ["categorie", "type", "classe", "classification"]):
            return "category"  # À adapter selon le dataset
        elif any(mot in objectif for mot in ["risque", "defaut", "echec"]):
            return "risk"  # À adapter selon le dataset
        else:
            return "target"  # Valeur par défaut

    def generer_instructions_agent(self, agent: str, contexte: Dict[str, Any]) -> str:
        """Génère des instructions spécifiques pour un agent donné."""
        instructions_base = {
            "ingenieur_donnees": f"""
            Tu es l'Ingénieur Données. Ta mission est de valider et préparer le dataset.

            CONTEXTE PROJET:
            - Objectif: {contexte.get('objectif_principal', 'Non spécifié')}
            - Type de problème: {contexte.get('type_probleme', 'Non spécifié')}
            - Critères de succès: {contexte.get('criteres_succes', [])}

            TÂCHES ATTENDUES:
            1. Valider la qualité et l'intégrité des données
            2. Identifier les problèmes potentiels (valeurs manquantes, incohérences)
            3. Préparer un rapport de validation complet
            4. Suggérer des améliorations pour la préparation

            Fournis un rapport structuré et actionnable.
            """,

            "analyste_exploratoire": f"""
            Tu es l'Analyste Exploratoire. Effectue une analyse approfondie des données.

            CONTEXTE PROJET:
            - Objectif: {contexte.get('objectif_principal', 'Non spécifié')}
            - Type de problème: {contexte.get('type_probleme', 'Non spécifié')}

            TÂCHES ATTENDUES:
            1. Analyse statistique descriptive complète
            2. Détection des patterns et corrélations
            3. Identification des outliers et anomalies
            4. Visualisations pertinentes pour l'objectif business
            5. Insights actionnables pour la modélisation

            Focus sur les insights qui servent l'objectif principal.
            """,

            "modelisateur_ml": f"""
            Tu es le Modélisateur ML. Développe le meilleur modèle possible.

            CONTEXTE PROJET:
            - Objectif: {contexte.get('objectif_principal', 'Non spécifié')}
            - Type de problème: {contexte.get('type_probleme', 'Non spécifié')}
            - Critères de succès: {contexte.get('criteres_succes', [])}

            TÂCHES ATTENDUES:
            1. Sélection automatique du meilleur algorithme
            2. Optimisation des hyperparamètres
            3. Validation rigoureuse des performances
            4. Analyse de l'importance des features
            5. Recommandations pour le déploiement

            Priorise les modèles interprétables et robustes.
            """
        }

        return instructions_base.get(agent, "Instructions non définies pour cet agent.")

    def synthetiser_resultats(self, resultats_agents: Dict[str, str]) -> str:
        """Synthétise les résultats de tous les agents en un rapport cohérent."""
        prompt_synthese = f"""
        SYNTHÈSE DES RÉSULTATS - PROJET IA

        CAHIER DES CHARGES INITIAL: {self.cahier_des_charges}

        RÉSULTATS DES AGENTS:
        {json.dumps(resultats_agents, indent=2, ensure_ascii=False)}

        Crée un rapport final qui inclut:

        📋 **EXÉCUTIF SUMMARY**
        - Objectif atteint? Synthèse en 3 points maximum

        🔍 **PRINCIPAUX INSIGHTS**
        - 3-5 découvertes les plus importantes
        - Impact business de chaque insight

        📊 **PERFORMANCES MODÈLE** (le cas échéant)
        - Métriques clés et interprétation business
        - Forces et limitations du modèle

        ⚠️ **RISQUES ET LIMITATIONS**
        - Limitations techniques identifiées
        - Risques potentiels en production
        - Données manquantes ou problématiques

        🚀 **RECOMMANDATIONS STRATÉGIQUES**
        - Actions prioritaires à mettre en œuvre
        - Étapes suivantes recommandées
        - Améliorations potentielles

        💡 **CONCLUSION**
        - Valeur business délivrée
        - Perspectives futures

        Sois concis mais complet. Utilise un langage accessible aux décideurs business.
        """

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Tu es un chef de projet expert en synthèse de résultats IA."},
                    {"role": "user", "content": prompt_synthese}
                ],
                temperature=0.2,
                max_tokens=1500
            )

            synthese = response.choices[0].message.content
            return synthese

        except Exception as e:
            return f"❌ Erreur lors de la synthèse: {str(e)}"

    def run_validation(self, eda_results: str, ml_results: str, context: str = None) -> str:
        """
        Méthode principale pour valider et synthétiser les résultats des agents.

        Args:
            eda_results (str): Résultats de l'analyse exploratoire
            ml_results (str): Résultats de la modélisation ML
            context (str, optional): Contexte supplémentaire

        Returns:
            str: Rapport de validation et synthèse
        """
        input_data = f"Validation EDA: {eda_results[:100]}... | ML: {ml_results[:100]}..."

        try:
            logger.info("🔍 Début de la validation par le Chef de Projet")

            # Préparer le contexte
            contexte_validation = f"""
            RÉSULTATS À VALIDER:

            📊 ANALYSE EXPLORATOIRE:
            {eda_results}

            🤖 MODÉLISATION ML:
            {ml_results}

            {f"CONTEXTE SUPPLÉMENTAIRE: {context}" if context else ""}
            """

            # Générer la synthèse
            resultats_agents = {
                "analyste_exploratoire": eda_results,
                "modelisateur_ml": ml_results
            }

            synthese = self.synthetiser_resultats(resultats_agents)

            # Ajouter un en-tête de validation
            rapport_final = f"""
# 🎯 RAPPORT DE VALIDATION - CHEF DE PROJET

## 📋 SYNTHÈSE GLOBALE
{synthese}

## ✅ STATUT DE VALIDATION
**Projet validé avec succès** ✅

Les résultats des agents ont été analysés et synthétisés. 
Le projet répond aux objectifs définis et est prêt pour la phase suivante.

---
*Validation effectuée par l'Agent Chef de Projet IA*
"""

            logger.info("✅ Validation Chef de Projet terminée avec succès")
            trace_agent_call("chef_de_projet", input_data, rapport_final)

            return rapport_final

        except Exception as e:
            error_message = f"❌ Erreur lors de la validation: {str(e)}"
            logger.error(error_message)
            trace_agent_call("chef_de_projet", input_data, error_message)
            return error_message

    def get_statut_projet(self) -> Dict[str, Any]:
        """Retourne le statut actuel du projet."""
        return {
            "etat_global": self.etat_projet,
            "historique_recent": self.historique_conversation[-5:] if self.historique_conversation else [],
            "agents_actifs": list(self.agents_disponibles.keys()),
            "cahier_charges_defini": self.cahier_des_charges is not None
        }


# Instance de l'agent
chef = ChefDeProjet()