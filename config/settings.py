import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Configuration Ollama
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1")
MODEL = os.getenv("MODEL", "llama3")

# Configuration des chemins
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "temp_data.csv")

# Créer le dossier data s'il n'existe pas
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

# Configuration MongoDB
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DATABASE_NAME = os.getenv("DATABASE_NAME", "data_agent_db")

# Client OpenAI configuré pour Ollama
client = OpenAI(
    base_url=OLLAMA_API_BASE,
    api_key="ollama",  # Ollama n'exige pas de clé API
)

# Configuration PyCaret
PYCARET_LOGS_PATH = os.path.join(BASE_DIR, "logs", "pycaret")
os.makedirs(PYCARET_LOGS_PATH, exist_ok=True)

# Configuration des modèles
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Configuration des visualisations
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)

# Configuration des rapports
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)