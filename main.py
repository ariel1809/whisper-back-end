# main.py - FastAPI Backend optimisé
import json
import time
import uuid
from pathlib import Path
from typing import List, Optional

import pandas as pd
import uvicorn
from bson import ObjectId
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from agents.analyste_exploratoire import AnalysteExploratoire
from agents.intent_classifier import classify_intent
# Import des agents réels
from agents.chef_de_projet import ChefDeProjet
from agents.ingenieur_donnees import IngenieurDonnees
from agents.modelisateur_ml import ModelisateurML
# Configuration
from config.settings import DATA_PATH, MONGO_URI
# Initialisation MongoDB
from utils.database import init_database
# Import du pipeline depuis workflows
from workflows.pipeline import run_pipeline, get_workflow_status

# Initialisation des agents
chef = ChefDeProjet()
ingenieur = IngenieurDonnees()
analyste = AnalysteExploratoire()
modelisateur = ModelisateurML()

# Initialisation de la base de données
db = init_database()

app = FastAPI(title="Data Science Agent System", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Modèles Pydantic simplifiés
class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    columns: List[str]
    status: str


class FileContext(BaseModel):
    id: str
    file_id: str
    target: Optional[str] = None
    status: bool = False


class Conversation(BaseModel):
    id: str
    title: str
    file_id: str
    messages: List[dict] = []
    updated_at: float
    created_at: float


class ChatRequest(BaseModel):
    prompt: str
    file_context_id: str
    target: Optional[str] = None


# Utilitaires
def generate_id():
    return str(uuid.uuid4())


def get_timestamp():
    return time.time()


def serialize_document(doc):
    """Convertit les documents MongoDB en dictionnaires JSON-serializable"""
    if isinstance(doc, ObjectId):
        return str(doc)
    if isinstance(doc, list):
        return [serialize_document(item) for item in doc]
    if isinstance(doc, dict):
        return {key: serialize_document(value) for key, value in doc.items()}
    return doc


async def run_pipeline_and_stream(prompt: str, file_context_id: str, target: str = None):
    """
    Exécute le pipeline et stream les résultats
    """
    print(f"🚀 Démarrage du pipeline pour: {prompt}")  # Debug

    async def generate():
        try:
            # Exécution du pipeline
            result = await run_pipeline(
                user_input=prompt,
                target=target,
                context=f"file_context_id: {file_context_id}"
            )

            print(f"📊 Résultat du pipeline: {result}")  # Debug

            # Stream des messages
            for message in result.get("messages", []):
                yield json.dumps({
                    "type": "agent_message",
                    "agent": message.get("role", "unknown"),
                    "content": message.get("content", ""),
                    "phase": message.get("phase", "unknown"),
                    "timestamp": get_timestamp()
                }) + "\n"

            # Résultat final
            yield json.dumps({
                "type": "final_result",
                "success": result.get("success", False),
                "validation_status": result.get("validation_status", "unknown"),
                "target_used": result.get("target_used", "unknown"),
                "has_errors": result.get("has_errors", False)
            }) + "\n"

        except Exception as e:
            print(f"❌ Erreur dans run_pipeline_and_stream: {str(e)}")  # Debug
            yield json.dumps({
                "type": "error",
                "content": f"Erreur lors de l'exécution du pipeline: {str(e)}"
            }) + "\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# Endpoints principaux
@app.post("/upload", response_model=FileUploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Upload un fichier CSV et extrait ses métadonnées
    """
    try:
        # Validation du type de fichier
        if not file.filename.endswith('.csv'):
            raise HTTPException(400, "Seuls les fichiers CSV sont supportés")

        file_id = generate_id()
        file_path = Path(DATA_PATH)

        # Sauvegarde du fichier
        Path(DATA_PATH).parent.mkdir(exist_ok=True)
        content = await file.read()
        file_path.write_bytes(content)

        # Analyse du fichier
        df = pd.read_csv(file_path)
        columns = df.columns.tolist()

        # Sauvegarde en base
        file_doc = {
            "id": file_id,
            "filename": file.filename,
            "size": len(content),
            "columns": columns,
            "uploaded_at": get_timestamp(),
            "status": "uploaded"
        }
        db.uploaded_files.insert_one(file_doc)

        return FileUploadResponse(
            file_id=file_id,
            filename=file.filename,
            columns=columns,
            status="uploaded"
        )

    except Exception as e:
        raise HTTPException(500, f"Erreur lors de l'upload: {str(e)}")


@app.post("/validate-file")
async def validate_file(file_id: str, target: str = Query(None)):
    """
    Valide un fichier uploadé et définit la variable cible
    """
    file_doc = db.uploaded_files.find_one({"id": file_id})
    if not file_doc:
        raise HTTPException(404, "Fichier non trouvé")

    # Validation RAPIDE avec l'ingénieur données
    try:
        file_path = Path(DATA_PATH)
        validation_result = ingenieur.run(str(file_path))

        file_context_id = generate_id()
        file_context = {
            "id": file_context_id,
            "file_id": file_id,
            "target": target,
            "validation_result": "validated",
            "status": "validated",
            "created_at": get_timestamp()
        }
        db.file_contexts.insert_one(file_context)

        # Mise à jour du statut du fichier
        db.uploaded_files.update_one(
            {"id": file_id},
            {"$set": {"status": "validated", "target": target}}
        )

        # Création automatique de la conversation avec messages initialisé
        conversation_id = generate_id()
        conversation = {
            "id": conversation_id,
            "title": f"Conversation - {file_doc['filename']}",
            "file_id": file_id,
            "file_context_id": file_context_id,
            "messages": [{"role": "system",
                          "content": "Fichier validé avec succès. Posez votre question pour lancer l'analyse des données.",
                          "timestamp": get_timestamp()}],  # S'assurer que messages existe
            "created_at": get_timestamp(),
            "updated_at": get_timestamp(),
            "status": "ready",
            "target": target
        }
        db.conversations.insert_one(conversation)

        return {
            "file_context_id": file_context_id,
            "conversation_id": conversation_id,
            "validation_result": "validated",
            "status": "validated"
        }

    except Exception as e:
        raise HTTPException(500, f"Erreur lors de la validation: {str(e)}")

@app.get("/files/{file_id}")
async def get_uploaded_file(file_id: str):
    """
    Récupère un fichier spécifique
    """
    file = db.uploaded_files.find_one({"id": file_id})
    if not file:
        raise HTTPException(404, "Fichier non trouvé")
    return serialize_document(file)


@app.post("/chat")
async def process_chat(
        prompt: str = Query(...),
        file_context_id: str = Query(...),
        target: Optional[str] = Query(None)
):
    """
    Traite une requête utilisateur via le pipeline d'agents
    """
    print(f"🔍 /chat appelé avec prompt: {prompt}, file_context_id: {file_context_id}")

    # Vérification du contexte de fichier
    file_context = db.file_contexts.find_one({"id": file_context_id})
    if not file_context:
        raise HTTPException(404, "Contexte de fichier non trouvé")

    if file_context.get("status") != "validated":
        raise HTTPException(400, "Fichier non validé")

    # Classification de l'intention
    file_doc = db.uploaded_files.find_one({"id": file_context["file_id"]})
    file_info = {
        "filename": file_doc["filename"],
        "columns": file_doc["columns"]
    } if file_doc else {}

    intent_result = classify_intent(prompt, file_info)

    # Si pas de pipeline nécessaire, retourner réponse directe
    if not intent_result.get("should_trigger_pipeline", True):
        # Sauvegarde du message dans la conversation
        conversation = db.conversations.find_one({"file_context_id": file_context_id})
        if conversation:
            db.conversations.update_one(
                {"id": conversation["id"]},
                {"$push": {"messages": {
                    "role": "assistant",
                    "content": intent_result["response_to_user"],
                    "timestamp": get_timestamp()
                }}}
            )

        return StreamingResponse(
            generate_simple_response(intent_result["response_to_user"]),
            media_type="text/event-stream"
        )

    # Création ou récupération de la conversation
    conversation = db.conversations.find_one({"file_context_id": file_context_id})
    if not conversation:
        conversation_id = generate_id()
        conversation = {
            "id": conversation_id,
            "title": f"Conversation - {file_context_id}",
            "file_id": file_context["file_id"],
            "file_context_id": file_context_id,
            "messages": [{"role": "user", "content": prompt, "timestamp": get_timestamp()}],
            "created_at": get_timestamp(),
            "updated_at": get_timestamp()
        }
        db.conversations.insert_one(conversation)
    else:
        conversation_id = conversation["id"]
        # Ajout du message utilisateur
        db.conversations.update_one(
            {"id": conversation_id},
            {"$push": {"messages": {"role": "user", "content": prompt, "timestamp": get_timestamp()}}}
        )

    # Exécution du pipeline avec streaming
    return await run_pipeline_and_stream(
        prompt=prompt,
        file_context_id=file_context_id,
        target=target or file_context.get("target")
    )


def generate_simple_response(message: str):
    """Génère une réponse simple sans pipeline"""
    import json
    import time

    def generate():
        # Message de l'assistant
        yield json.dumps({
            "type": "agent_message",
            "agent": "assistant",
            "content": message,
            "phase": "direct_response",
            "timestamp": time.time()
        }) + "\n"

        # Résultat final immédiat
        yield json.dumps({
            "type": "final_result",
            "success": True,
            "validation_status": "direct_response",
            "target_used": "none",
            "has_errors": False
        }) + "\n"

    return generate()


@app.get("/workflow/status")
async def get_workflow_status_endpoint():
    """
    Retourne le statut du workflow LangGraph
    """
    return get_workflow_status()


@app.get("/conversations")
async def get_conversations():
    """
    Liste toutes les conversations
    """
    conversations = list(db.conversations.find().sort("updated_at", -1))
    return serialize_document(conversations)


@app.post("/conversations/new")
async def create_conversation(file_id: str = Query(...)):
    uploaded_file = db.uploaded_files.find_one({"id": file_id})
    if not uploaded_file:
        raise HTTPException(404, "Fichier non trouvé")

    file_context_id = generate_id()
    conversation_id = generate_id()

    # S'assurer que messages est toujours initialisé
    conversation = {
        "id": conversation_id,
        "title": f"Nouvelle Conversation pour {uploaded_file['filename']}",
        "file_id": file_id,
        "file_context_id": file_context_id,
        "messages": [],  # Toujours initialiser comme tableau vide
        "updated_at": get_timestamp(),
        "created_at": get_timestamp(),
        "status": "created",
        "target": uploaded_file.get("target")
    }
    db.conversations.insert_one(conversation)
    return serialize_document(conversation)

@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """
    Récupère une conversation spécifique
    """
    conversation = db.conversations.find_one({"id": conversation_id})
    if not conversation:
        raise HTTPException(404, "Conversation non trouvée")
    return serialize_document(conversation)


@app.get("/files")
async def get_uploaded_files():
    """
    Liste tous les fichiers uploadés
    """
    files = list(db.uploaded_files.find().sort("uploaded_at", -1))
    return serialize_document(files)


@app.get("/file-contexts/{file_context_id}")
async def get_file_context(file_context_id: str):
    """
    Récupère le contexte d'un fichier
    """
    file_context = db.file_contexts.find_one({"id": file_context_id})
    if not file_context:
        raise HTTPException(404, "Contexte de fichier non trouvé")
    return serialize_document(file_context)


@app.get("/health")
async def health_check():
    """
    Endpoint de santé de l'application
    """
    return {
        "status": "healthy",
        "timestamp": get_timestamp(),
        "agents_ready": True,
        "database_connected": db is not None,
        "workflow_status": "active"
    }


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """
    Supprime une conversation
    """
    result = db.conversations.delete_one({"id": conversation_id})
    if result.deleted_count == 0:
        raise HTTPException(404, "Conversation non trouvée")
    return {"status": "deleted"}


@app.delete("/files/{file_id}")
async def delete_file(file_id: str):
    """
    Supprime un fichier et son contexte
    """
    # Suppression du fichier physique
    file_doc = db.uploaded_files.find_one({"id": file_id})
    if file_doc:
        file_path = Path(DATA_PATH)
        if file_path.exists():
            file_path.unlink()

    # Suppression en base
    db.uploaded_files.delete_one({"id": file_id})
    db.file_contexts.delete_many({"file_id": file_id})
    db.conversations.delete_many({"file_id": file_id})

    return {"status": "deleted"}


# Gestion des erreurs globales
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Erreur interne du serveur", "details": str(exc)}
    )


# Événement de démarrage
@app.on_event("startup")
async def startup_event():
    """Initialisation au démarrage de l'application"""
    print("🚀 Démarrage de l'application Data Science Agent System")
    print(f"📁 DATA_PATH: {DATA_PATH}")
    print(f"🗄️  MongoDB: {MONGO_URI}")
    print("🤖 Workflow LangGraph initialisé")
    print(f"📊 Statut workflow: {get_workflow_status()}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )