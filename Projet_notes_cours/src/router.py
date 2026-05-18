import requests
import time
from .config import GROQ_API_KEY

def is_internet_available():
    """Vérifie si la connexion internet est active."""
    try:
        requests.get("https://www.google.com", timeout=3)
        return True
    except requests.RequestException:
        return False

def check_groq_status():
    """
    Vérifie si Groq est disponible et si le quota n'est pas dépassé.
    On fait un petit test léger ou on se base sur l'historique récent.
    """
    if not is_internet_available():
        return False, "Pas d'internet"
    
    # On pourrait faire un appel minimaliste ici, 
    # mais on va plutôt gérer ça par exception dans le pipeline.
    return True, "OK"

def get_routing_decision():
    """
    Décide du chemin à prendre : 'groq' ou 'local'.
    """
    internet_ok, msg = check_groq_status()
    if internet_ok:
        return "groq"
    else:
        print(f"🔀 Routage vers LOCAL : {msg}")
        return "local"
