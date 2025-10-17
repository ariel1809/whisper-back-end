# utils/tracing.py
import logging

# Désactiver OpenTelemetry si aucun collector n'est configuré
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def trace_agent_call(agent_name: str, input_data: str, output_data: str):
    """Trace un appel d'agent pour observabilité (mode simplifié sans OpenTelemetry)."""
    try:
        logger.info(f"Agent: {agent_name}, Input: {input_data}, Output: {output_data}")
    except Exception as e:
        logger.error(f"Erreur de tracing : {str(e)}")