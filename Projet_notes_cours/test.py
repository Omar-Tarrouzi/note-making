import cv2
import easyocr
import ollama
import os
import sys

# Ajoute le dossier racine au chemin de recherche de Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import direct de la fonction
try:
    from src.predict_logic import predict_course
except ModuleNotFoundError:
    # Si l'import relatif échoue encore, on essaie l'import direct selon ta structure
    from src.predict_logic import predict_course

def run_full_pipeline(image_path):
    print(f"--- Traitement de l'image : {os.path.basename(image_path)} ---")

    # 1. PRÉTRAITEMENT OPENCV
    img = cv2.imread(image_path)
    if img is None: 
        return "Erreur", f"Fichier introuvable ou chemin mal écrit : {image_path}"
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    processed = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    # 2. EXTRACTION OCR
    print("[1/3] Extraction du texte (EasyOCR)...")
    reader = easyocr.Reader(['fr', 'en'], gpu=False) 
    results = reader.readtext(processed, detail=0)
    full_text = " ".join(results)

    if not full_text.strip():
        return "Inconnue", "Aucun texte détecté."

    # 3. CLASSIFICATION VIA LLAMA
    print("[2/3] Classification du cours...")
    matiere = predict_course(full_text)
    print(f" -> Matière détectée : {matiere}")

    # 4. GÉNÉRATION DU RÉSUMÉ
    print("[3/3] Génération du résumé (Llama 3.2)...")
    summary_prompt = f"""
    Tu es un expert en {matiere}. 
    Résume ces notes de tableau : {full_text}
    Fais un résumé structuré en français (Titre, Points clés, Concepts).
    """

    try:
        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': summary_prompt}])
        return matiere, response['message']['content']
    except Exception as e:
        return matiere, f"Erreur Llama : {str(e)}"

# --- EXECUTION ---
if __name__ == "__main__":
    # Test avec ton image de Fourier (vérifie bien le nom du fichier !)
    img_test = r"C:\Users\loukh\Documents\4IA-S8\PFA\note-making\Projet_notes_cours\data\raw_DL\WhatsApp Image 2026-03-04 at 15.04.07.jpeg"
    
    if os.path.exists(img_test):
        matiere, resume = run_full_pipeline(img_test)
        print("\n" + "="*50)
        print(f"MATIÈRE DÉTECTÉE : {matiere}")
        print("-" * 50)
        print(resume)
        print("="*50)
    else:
        print(f"ERREUR : L'image n'existe pas ici : {img_test}")