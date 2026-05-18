import cv2
import os

def preprocess_for_ocr(image_path):
    """
    Nettoie l'image (contraste et seuillage) pour améliorer l'OCR.
    Sauvegarde le résultat dans data/processed/
    """
    # 1. Charger l'image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erreur : Impossible de lire l'image {image_path}")
        return image_path

    # 2. Passage en nuances de gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Flou léger pour réduire le bruit des schémas (traits de stylos, grains)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # 4. Seuillage adaptatif (Idéal pour les tableaux blancs et circuits)
    # On rend le fond blanc et le texte/traits bien noirs
    processed = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    # 5. Créer le dossier de sortie s'il n'existe pas
    output_dir = os.path.join("data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    
    # 6. Sauvegarder
    filename = os.path.basename(image_path)
    processed_path = os.path.join(output_dir, "proc_" + filename)
    cv2.imwrite(processed_path, processed)
    
    return processed_path