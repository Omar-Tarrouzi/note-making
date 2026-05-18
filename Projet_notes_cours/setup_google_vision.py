import os
import json
from dotenv import load_dotenv

# Charger le .env
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Méthode 1: Utiliser la clé API directement (plus simple)
# Mets ta clé API dans une variable d'environnement
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY', '')

# Méthode 2: Utiliser un fichier de credentials (recommandé pour production)
credentials = {
    "type": "service_account",
    "project_id": "ton-projet-id",
    "private_key_id": "ta_private_key_id",
    # ... (télécharge le fichier JSON depuis Google Cloud Console)
}

with open('google_credentials.json', 'w') as f:
    json.dump(credentials, f)

print("✅ Credentials configurés")