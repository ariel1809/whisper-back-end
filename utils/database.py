# utils/database.py
from pymongo import MongoClient
from config.settings import MONGO_URI, DATABASE_NAME
import logging

logger = logging.getLogger(__name__)


class DatabaseManager:
    def __init__(self):
        self.client = None
        self.db = None

    def connect(self):
        """Établit la connexion à MongoDB"""
        try:
            self.client = MongoClient(MONGO_URI)
            self.db = self.client[DATABASE_NAME]

            # Créer les collections avec index si elles n'existent pas
            collections = self.db.list_collection_names()

            if 'uploaded_files' not in collections:
                self.db.uploaded_files.create_index("id", unique=True)

            if 'file_contexts' not in collections:
                self.db.file_contexts.create_index("id", unique=True)

            if 'conversations' not in collections:
                self.db.conversations.create_index("id", unique=True)

            # Test de connexion
            self.client.admin.command('ping')
            logger.info("✅ Connecté à MongoDB")
            return self.db

        except Exception as e:
            logger.error(f"❌ Erreur de connexion MongoDB: {e}")
            return None

    def get_database(self):
        """Retourne l'instance de la base de données"""
        if self.db is None:
            return self.connect()
        return self.db

    def close_connection(self):
        """Ferme la connexion MongoDB"""
        if self.client:
            self.client.close()
            logger.info("🔌 Connexion MongoDB fermée")


# Instance globale
db_manager = DatabaseManager()


def get_database():
    """Fonction utilitaire pour obtenir la base de données"""
    return db_manager.get_database()


def init_database():
    """Initialise la base de données au démarrage"""
    return db_manager.connect()