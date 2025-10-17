import re
import pandas as pd
from typing import Dict, Any, List


def classify_intent(prompt: str, file_info: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Classifie l'intention et détermine si le pipeline est nécessaire
    """
    prompt_lower = prompt.lower()

    # Récupérer les colonnes disponibles
    dataset_columns = file_info.get('columns', []) if file_info else []

    # 1. Détection des intentions qui ne nécessitent PAS le pipeline
    simple_intentions = {
        'salutation': [
            r'bonjour', r'bonsoir', r'salut', r'coucou', r'hello', r'hi ',
            r'ça va', r'comment ça va', r'comment vas-tu'
        ],
        'question_generale': [
            r'qui es-tu', r'c\'est quoi', r'qu\'est-ce que', r'explique',
            r'peux-tu m\'aider', r'aide-moi', r'que fais-tu'
        ],
        'statut_systeme': [
            r'statut', r'status', r'santé', r'health', r'fonctionnes-tu',
            r'es-tu là', r'es-tu en ligne'
        ]
    }

    for intent_type, patterns in simple_intentions.items():
        if any(re.search(pattern, prompt_lower) for pattern in patterns):
            return {
                "should_trigger_pipeline": False,
                "intent_type": intent_type,
                "response_to_user": generate_simple_response(intent_type, prompt),
                "analysis_type": "simple_response"
            }

    # 2. Détection des intentions de prédiction
    prediction_patterns = [
        r'prédi[rs]e[rz]?\s+(?:l[ea]\s+)?(\w+)',
        r'quel\s+(?:est|serait)\s+(?:l[ea]\s+)?(\w+)',
        r'estimer?\s+(?:l[ea]\s+)?(\w+)',
        r'deviner?\s+(?:l[ea]\s+)?(\w+)',
        r'probable\s+(?:valeur\s+)?(?:de\s+)?(\w+)',
        r'prévoir?\s+(?:l[ea]\s+)?(\w+)'
    ]

    target_variable = None
    for pattern in prediction_patterns:
        match = re.search(pattern, prompt_lower)
        if match:
            detected_target = match.group(1)
            if detected_target in dataset_columns:
                target_variable = detected_target
                break

    # 3. Extraction des features depuis le prompt
    features = {}
    if target_variable:
        features = extract_features_from_prompt(prompt_lower, dataset_columns)

    # 4. Déterminer si on a besoin du pipeline complet
    needs_pipeline = (
            target_variable is not None or
            any(word in prompt_lower for word in [
                'analyser', 'analyser', 'modèle', 'machine learning', 'ml',
                'entraîner', 'train', 'prédire', 'classer', 'régression',
                'classification', 'importance', 'influence'
            ])
    )

    return {
        "should_trigger_pipeline": needs_pipeline,
        "intent_type": "prediction" if target_variable else "analysis",
        "target_variable": target_variable,
        "features": features,
        "analysis_type": "prediction" if target_variable else "exploratory",
        "response_to_user": None
    }


def extract_features_from_prompt(prompt_lower: str, dataset_columns: List[str]) -> Dict[str, Any]:
    """Extrait les features depuis le prompt"""
    features = {}

    # Patterns pour les valeurs numériques
    for col in dataset_columns:
        numeric_patterns = [
            rf'{col}\s*[=:]?\s*(\d+(?:\.\d+)?)',
            rf'(\d+(?:\.\d+)?)\s*(?:{col})',
        ]

        for pattern in numeric_patterns:
            match = re.search(pattern, prompt_lower)
            if match:
                try:
                    features[col] = float(match.group(1))
                    break
                except ValueError:
                    pass

    # Patterns pour les valeurs catégorielles
    categorical_patterns = {
        'sex': {
            'male': r'\b(homme|male|masculin)\b',
            'female': r'\b(femme|female|féminin)\b'
        },
        'smoker': {
            'yes': r'\b(fumeur|smoker|oui)\b',
            'no': r'\b(non-fumeur|non fumeur|non-smoker)\b'
        },
        'region': {
            'southwest': r'\b(sud-ouest|southwest)\b',
            'southeast': r'\b(sud-est|southeast)\b',
            'northwest': r'\b(nord-ouest|northwest)\b',
            'northeast': r'\b(nord-est|northeast)\b'
        }
    }

    for col, patterns in categorical_patterns.items():
        if col in dataset_columns:
            for value, pattern in patterns.items():
                if re.search(pattern, prompt_lower):
                    features[col] = value
                    break

    return features


def generate_simple_response(intent_type: str, original_prompt: str) -> str:
    """Génère des réponses pour les intentions simples"""
    responses = {
        'salutation': "👋 Bonjour ! Je suis votre assistant Data Science. Je peux vous aider à analyser vos données, créer des modèles prédictifs ou répondre à vos questions. Que souhaitez-vous faire ?",
        'question_generale': "🤖 Je suis un système d'agents Data Science spécialisé dans l'analyse de données et le machine learning. Je peux analyser vos datasets, créer des modèles prédictifs et répondre à vos questions métier.",
        'statut_systeme': "✅ Système opérationnel ! Tous les agents sont prêts à analyser vos données. Uploader un fichier CSV pour commencer."
    }

    return responses.get(intent_type, "Je suis prêt à analyser vos données. Uploader un fichier CSV pour commencer.")