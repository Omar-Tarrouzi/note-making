import os
import cv2
import easyocr
import pandas as pd

# Chemins relatifs depuis la racine du projet
BASE_DIR = "data"
FOLDERS = {"raw_DL": "Deep Learning", "raw_Analyse": "Analyse de Données"}
OUTPUT_CSV = "data/dataset_cours.csv"

def generate_csv():
    print("--- [1/2] Initialisation EasyOCR (CPU) ---")
    reader = easyocr.Reader(['fr', 'en'], gpu=False)
    dataset = []

    for folder, label in FOLDERS.items():
        folder_path = os.path.join(BASE_DIR, folder)
        if not os.path.exists(folder_path):
            print(f"[!] Dossier {folder_path} introuvable.")
            continue

        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"\nTraitement de {len(images)} images dans {folder}...")

        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            # Prétraitement léger
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            processed = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

            # OCR
            print(f"Lecture : {img_name}")
            results = reader.readtext(processed, detail=0)
            text = " ".join(results).strip()

            if text:
                dataset.append({"text": text, "label": label})

    # Sauvegarde
    df = pd.DataFrame(dataset)
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"\n[SUCCÈS] CSV créé avec {len(df)} lignes dans {OUTPUT_CSV}")

if __name__ == "__main__":
    generate_csv()