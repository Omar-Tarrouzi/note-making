import os
import cv2
import easyocr
import pickle
import ollama

# Configuration des chemins
MODEL_PATH = "models/classifier.pkl"

def run_pipeline(image_path):
    print(f"\n--- Traitement de l'image : {os.path.basename(image_path)} ---")

    # 1. Étape OCR
    print("[1/3] Extraction du texte...")
    reader = easyocr.Reader(['fr', 'en'], gpu=False) # On reste sur CPU pour la stabilité
    result = reader.readtext(image_path, detail=0)
    raw_text = " ".join(result)
    
    if not raw_text.strip():
        return "Erreur : Aucun texte détecté sur l'image."

    # 2. Étape Classification
    print("[2/3] Classification du cours...")
    with open(MODEL_PATH, 'rb') as f:
        vectorizer, clf = pickle.load(f)
    
    text_vec = vectorizer.transform([raw_text])
    prediction = clf.predict(text_vec)[0]
    print(f" -> Matière détectée : {prediction}")

    # 3. Étape Résumé avec Llama 3.2
    print(f"[3/3] Génération du résumé (Llama 3.2)...")
    prompt = f"""
    Tu es un assistant étudiant expert en {prediction}. 
    Voici les notes extraites d'un tableau ou d'un cahier :
    ---
    {raw_text}
    ---
    Fais un résumé structuré en français avec :
    1. Un titre pertinent.
    2. Les points clés à retenir.
    3. Une brève explication des concepts techniques mentionnés.
    Sois précis et pédagogique.
    """
    
    response = ollama.generate(model='llama3.2', prompt=prompt)
    summary = response['response']

    return {
        "matiere": prediction,
        "resume": summary
    }

if __name__ == "__main__":
    # Teste avec une image que tu as dans tes dossiers
    # Remplace par le chemin d'une de tes images
    test_img = "C:\Users\loukh\Documents\4IA-S8\PFA\note-making\Projet_notes_cours\data\raw_DL\WhatsApp Image 2026-03-18 at 15.17.59.jpeg" 
    
    if os.path.exists(test_img):
        resultat = run_pipeline(test_img)
        print("\n====================================")
        print(f"MATIÈRE : {resultat['matiere']}")
        print("------------------------------------")
        print(resultat['resume'])
        print("====================================")
    else:
        print("Veuillez fournir un chemin d'image valide pour le test.")