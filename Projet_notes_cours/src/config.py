import os
from dotenv import load_dotenv

# Charger les variables d'environnement depuis le fichier .env
# (cherche automatiquement le .env à la racine du projet)
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

# API Keys (lues depuis .env)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Models
OLLAMA_MODEL = "llama3.2"
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct" 
GROQ_TEXT_MODEL = "llama-3.3-70b-versatile"

# Paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(ROOT_DIR, "data/raw")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
DATASET_CSV = os.path.join(ROOT_DIR, "data/dataset_cours.csv")
SVM_MODEL_PATH = os.path.join(ROOT_DIR, "models/classifier.pkl")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# Google Drive Folders (Mapping Matière -> Folder ID)
DRIVE_FOLDERS = {
    "Deep Learning": os.getenv("DRIVE_FOLDER_DEEP_LEARNING", ""),
    "Analyse": os.getenv("DRIVE_FOLDER_ANALYSE", ""),
    "Data": os.getenv("DRIVE_FOLDER_ANALYSE", ""),
    "Donnees": os.getenv("DRIVE_FOLDER_ANALYSE", ""),
}
DEFAULT_FOLDER_ID = os.getenv("DEFAULT_FOLDER_ID", "")

# Create directories if they don't exist
os.makedirs(DATA_RAW_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
