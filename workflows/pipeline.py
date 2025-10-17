from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Optional
import operator
from agents import chef_de_projet, ingenieur_donnees, analyste_exploratoire, modelisateur_ml, intent_classifier
from config.settings import DATA_PATH
import asyncio
import logging

# Configuration logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """État du système multi-agents avec tous les champs nécessaires."""
    user_input: str
    data_path: str
    data_analysis: str
    eda_results: str
    ml_results: str
    validation_status: str
    messages: Annotated[list, operator.add]
    target: Optional[str]
    context: Optional[str]
    current_phase: str
    error: Optional[str]
    should_continue: bool


async def call_ingenieur(state: AgentState) -> AgentState:
    """Appelle l'agent Ingénieur Données."""
    try:
        logger.info("🔧 Début de l'étape Ingénieur Données")

        # Préparer le contexte pour l'ingénieur
        contexte_ing = f"Objectif: {state['user_input']}. Cible: {state.get('target', 'à déterminer')}"

        result = await asyncio.to_thread(
            ingenieur_donnees.ingenieur.run,
            DATA_PATH,
            context=contexte_ing
        )

        state["data_path"] = DATA_PATH
        state["data_analysis"] = result
        state["messages"].append({"role": "data_engineer", "content": result, "phase": "data_validation"})
        state["current_phase"] = "data_validated"
        state["should_continue"] = "Erreur" not in result

        logger.info("✅ Ingénieur Données terminé")

    except Exception as e:
        error_msg = f"Erreur Ingénieur Données: {str(e)}"
        logger.error(error_msg)
        state["error"] = error_msg
        state["should_continue"] = False
        state["messages"].append({"role": "error", "content": error_msg})

    return state


async def call_analyste(state: AgentState) -> AgentState:
    """Appelle l'agent Analyste Exploratoire."""
    try:
        if not state.get("should_continue", True):
            logger.warning("⏸️  Analyse exploratoire ignorée (workflow interrompu)")
            return state

        logger.info("📊 Début de l'étape Analyse Exploratoire")

        # Vérifier que la validation des données a réussi
        validation_result = state.get("data_analysis", "")
        if "Erreur" in validation_result:
            state["should_continue"] = False
            state["messages"].append({
                "role": "warning",
                "content": "Analyse exploratoire annulée: données non validées"
            })
            return state

        contexte_analyste = f"Objectif: {state['user_input']}. Cible: {state.get('target', 'à déterminer')}"

        result = await asyncio.to_thread(
            analyste_exploratoire.analyste.run,
            validation_result,
            context=contexte_analyste
        )

        # CORRECTION: Vérifier si c'est une string avant de chercher "Erreur"
        if isinstance(result, str) and "Erreur" in result:
            state["should_continue"] = False
        else:
            state["should_continue"] = True

        state["eda_results"] = result
        state["messages"].append({"role": "data_analyst", "content": result, "phase": "exploratory_analysis"})
        state["current_phase"] = "analysis_completed"

        logger.info("✅ Analyse Exploratoire terminée")

    except Exception as e:
        error_msg = f"Erreur Analyse Exploratoire: {str(e)}"
        logger.error(error_msg)
        state["error"] = error_msg
        state["should_continue"] = False
        state["messages"].append({"role": "error", "content": error_msg})

    return state


async def call_modelisateur(state: AgentState) -> AgentState:
    """Appelle l'agent Modélisateur ML."""
    try:
        if not state.get("should_continue", True):
            logger.warning("⏸️  Modélisation ignorée (workflow interrompu)")
            return state

        logger.info("🤖 Début de l'étape Modélisation ML")

        # Vérifier que l'analyse exploratoire a réussi
        if "Erreur" in state.get("eda_results", ""):
            state["should_continue"] = False
            state["messages"].append({
                "role": "warning",
                "content": "Modélisation annulée: analyse exploratoire échouée"
            })
            return state

        # Déterminer la variable cible
        target = state.get("target")
        if not target:
            # Logique de détection automatique de la cible
            target = _detect_target_from_context(state)
            state["target"] = target
            logger.info(f"🎯 Cible automatiquement détectée: {target}")

        validation_result = state.get("data_analysis", "")

        result = await asyncio.to_thread(
            modelisateur_ml.modelisateur.run,
            target,
            validation_result,
            context=state.get("context", "")
        )

        state["ml_results"] = result
        state["messages"].append({"role": "ml_engineer", "content": result, "phase": "model_training"})
        state["current_phase"] = "model_trained"
        state["should_continue"] = "Erreur" not in result

        logger.info("✅ Modélisation ML terminée")

    except Exception as e:
        error_msg = f"Erreur Modélisation ML: {str(e)}"
        logger.error(error_msg)
        state["error"] = error_msg
        state["should_continue"] = False
        state["messages"].append({"role": "error", "content": error_msg})

    return state


# Dans pipeline.py - amélioration de _detect_target_from_context
def _detect_target_from_context(state: AgentState) -> str:
    """Détecte automatiquement la variable cible basée sur le contexte et les données."""
    user_input = state.get("user_input", "").lower()

    try:
        # Charger les données pour analyse
        import pandas as pd
        df = pd.read_csv(DATA_PATH)
        columns = df.columns.tolist()

        # 1. Recherche basée sur l'intention utilisateur
        if any(word in user_input for word in ["prix", "cout", "valeur", "montant", "price", "cost", "charge"]):
            for col in columns:
                if any(keyword in col.lower() for keyword in ['price', 'cost', 'amount', 'charge', 'value']):
                    return col

        elif any(word in user_input for word in ["categorie", "type", "classe", "classification", "category"]):
            for col in columns:
                if any(keyword in col.lower() for keyword in ['category', 'type', 'class', 'label']):
                    return col

        elif any(word in user_input for word in ["risque", "defaut", "echec", "risk", "default", "failure"]):
            for col in columns:
                if any(keyword in col.lower() for keyword in ['risk', 'default', 'failure', 'churn']):
                    return col

        elif any(word in user_input for word in ["satisfaction", "score", "rating", "note"]):
            for col in columns:
                if any(keyword in col.lower() for keyword in ['score', 'rating', 'satisfaction', 'note']):
                    return col

        # 2. Recherche par type de données
        for col in columns:
            col_lower = col.lower()
            # Éviter les IDs et dates comme cibles
            if any(exclude in col_lower for exclude in ['id', 'date', 'time', 'index']):
                continue

            # Préférer les colonnes numériques pour la régression
            if df[col].dtype in ['int64', 'float64'] and df[col].nunique() > 10:
                return col

            # Ou les colonnes catégorielles avec peu de valeurs pour la classification
            if df[col].dtype == 'object' and 2 <= df[col].nunique() <= 10:
                return col

        # 3. Fallback: dernière colonne (sauf si c'est un ID)
        if columns and 'id' not in columns[-1].lower():
            return columns[-1]

        # 4. Fallback final
        return "target"

    except Exception as e:
        logger.error(f"Erreur détection cible: {e}")
        # Fallback basé sur le texte uniquement
        if any(word in user_input for word in ["prix", "cout", "valeur", "price", "cost"]):
            return "price"
        elif any(word in user_input for word in ["categorie", "type", "class"]):
            return "category"
        else:
            return "target"


async def call_chef_validation(state: AgentState) -> AgentState:
    """Appelle l'agent Chef de Projet pour la validation finale."""
    try:
        if not state.get("should_continue", True):
            logger.warning("⏸️  Validation ignorée (workflow interrompu)")
            return state

        logger.info("👑 Début de l'étape Validation Chef de Projet")

        # Préparer le contexte pour le chef de projet
        contexte_chef = f"""
        Objectif utilisateur: {state['user_input']}
        Variable cible: {state.get('target', 'Non spécifiée')}
        Contexte supplémentaire: {state.get('context', 'Aucun')}
        """

        result = await asyncio.to_thread(
            chef_de_projet.chef.run_validation,
            state.get("eda_results", ""),
            state.get("ml_results", ""),
            contexte_chef
        )

        state["messages"].append({"role": "project_manager", "content": result, "phase": "final_validation"})
        state["current_phase"] = "project_completed"
        state[
            "validation_status"] = "validated" if "valide" in result.lower() or "succès" in result.lower() else "needs_adjustment"

        logger.info("✅ Validation Chef de Projet terminée")

    except Exception as e:
        error_msg = f"Erreur Validation Chef de Projet: {str(e)}"
        logger.error(error_msg)
        state["error"] = error_msg
        state["validation_status"] = "error"
        state["messages"].append({"role": "error", "content": error_msg})

    return state


def should_continue_to_analysis(state: AgentState) -> str:
    """Décide si on continue vers l'analyse exploratoire."""
    if not state.get("should_continue", True):
        return "end_workflow"
    return "analyste"


def should_continue_to_modelisation(state: AgentState) -> str:
    """Décide si on continue vers la modélisation."""
    if not state.get("should_continue", True):
        return "end_workflow"
    return "modelisateur"


def should_continue_to_validation(state: AgentState) -> str:
    """Décide si on continue vers la validation."""
    if not state.get("should_continue", True):
        return "end_workflow"
    return "chef_validation"


def should_retry_or_end(state: AgentState) -> str:
    """Décide si on refait une étape ou on termine."""
    validation_status = state.get("validation_status", "")

    if validation_status == "needs_adjustment":
        # Retour à l'analyse pour ajustements
        return "analyste"
    elif validation_status == "error":
        # Terminer avec erreur
        return "end_workflow_error"
    else:
        # Terminer avec succès
        return "end_workflow_success"


# Construction du workflow amélioré
workflow = StateGraph(AgentState)

# Ajout des nodes
workflow.add_node("ingenieur", call_ingenieur)
workflow.add_node("analyste", call_analyste)
workflow.add_node("modelisateur", call_modelisateur)
workflow.add_node("chef_validation", call_chef_validation)

# Définition du flux conditionnel
workflow.set_entry_point("ingenieur")

# Flux principal avec conditions de continuation
workflow.add_conditional_edges(
    "ingenieur",
    should_continue_to_analysis,
    {
        "analyste": "analyste",
        "end_workflow": END
    }
)

workflow.add_conditional_edges(
    "analyste",
    should_continue_to_modelisation,
    {
        "modelisateur": "modelisateur",
        "end_workflow": END
    }
)

workflow.add_conditional_edges(
    "modelisateur",
    should_continue_to_validation,
    {
        "chef_validation": "chef_validation",
        "end_workflow": END
    }
)

workflow.add_conditional_edges(
    "chef_validation",
    should_retry_or_end,
    {
        "analyste": "analyste",
        "end_workflow_success": END,
        "end_workflow_error": END
    }
)

# Compilation du graph
app_graph = workflow.compile()


# Fonction pour exécuter le pipeline
async def run_pipeline(user_input: str, target: str = None, context: str = None) -> dict:
    """Exécute le pipeline complet de data science avec classification d'intentions."""
    logger.info(f"🚀 Démarrage du pipeline avec: {user_input}")

    # Étape 1: Classification d'intention
    try:
        # Récupérer les colonnes disponibles pour aider la classification
        import pandas as pd
        df = pd.read_csv(DATA_PATH)
        available_columns = df.columns.tolist()
    except:
        available_columns = []

    intent_result = intent_classifier.classify_intent(user_input, available_columns)

    # Si pas besoin de pipeline, retourner réponse directe
    if not intent_result.get("should_trigger_pipeline", True):
        initial_state = AgentState(
            user_input=user_input,
            data_path=DATA_PATH,
            data_analysis="",
            eda_results="",
            ml_results="",
            validation_status="direct_response",
            messages=[],
            target=target,
            context=context,
            current_phase="direct_response",
            error=None,
            should_continue=False
        )

        final_state = await handle_direct_response(initial_state, intent_result["response_to_user"])

        return {
            "success": True,
            "final_phase": "direct_response",
            "validation_status": "direct_response",
            "target_used": "none",
            "messages": final_state.get("messages", []),
            "error": None,
            "has_errors": False
        }

    # Sinon, exécuter le pipeline normal
    initial_state = AgentState(
        user_input=user_input,
        data_path=DATA_PATH,
        data_analysis="",
        eda_results="",
        ml_results="",
        validation_status="pending",
        messages=[],
        target=target,
        context=context,
        current_phase="initialized",
        error=None,
        should_continue=True
    )

    try:
        final_state = None
        async for state in app_graph.astream(initial_state):
            final_state = state
            logger.info(f"📈 Phase actuelle: {state.get('current_phase', 'unknown')}")

        # Préparer le résultat final
        if final_state:
            result = {
                "success": final_state.get("validation_status") == "validated",
                "final_phase": final_state.get("current_phase", "unknown"),
                "validation_status": final_state.get("validation_status", "unknown"),
                "target_used": final_state.get("target", "unknown"),
                "messages": final_state.get("messages", []),
                "error": final_state.get("error"),
                "has_errors": final_state.get("error") is not None
            }

            logger.info(f"🏁 Pipeline terminé - Succès: {result['success']}")
            return result
        else:
            raise Exception("Aucun état final retourné par le pipeline")

    except Exception as e:
        logger.error(f"💥 Erreur lors de l'exécution du pipeline: {str(e)}")
        return {
            "success": False,
            "final_phase": "error",
            "validation_status": "error",
            "target_used": target,
            "messages": [{"role": "system_error", "content": f"Erreur système: {str(e)}"}],
            "error": str(e),
            "has_errors": True
        }


# Fonction utilitaire pour obtenir le statut du workflow
def get_workflow_status() -> dict:
    """Retourne des informations sur le workflow."""
    return {
        "nodes": list(app_graph.nodes),
        "graph_structure": "Conditionnel avec gestion d'erreurs",
        "supported_phases": [
            "data_validation",
            "exploratory_analysis",
            "model_training",
            "final_validation"
        ]
    }

async def handle_direct_response(state: AgentState, message: str) -> AgentState:
    """Gère une réponse directe sans exécuter le pipeline complet"""
    state["messages"].append({
        "role": "assistant",
        "content": message,
        "phase": "direct_response"
    })
    state["current_phase"] = "completed"
    state["should_continue"] = False
    state["validation_status"] = "direct_response"
    return state