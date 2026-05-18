import os
import easyocr
import pickle
import ollama
import cv2
import time
import numpy as np
import json
import torch
import re
from .config import SVM_MODEL_PATH, OLLAMA_MODEL

class LocalPipeline:
    def __init__(self):
        print("⏳ Initialisation du pipeline local...")
        # Initialisation silencieuse du reader
        self.reader = None
        self.vectorizer = None
        self.clf = None
        self._load_svm()

    def _load_svm(self):
        if os.path.exists(SVM_MODEL_PATH):
            with open(SVM_MODEL_PATH, 'rb') as f:
                self.vectorizer, self.clf = pickle.load(f)
            print("INFO:     [SVM] Modèle chargé avec succès.")
        else:
            print("INFO:     [SVM] ⚠️ Modèle SVM introuvable.")

    def preprocess_image(self, img_path: str) -> np.ndarray:
        """Étape 2 — Prétraitement image"""
        img = cv2.imread(img_path)
        if img is None:
            return None
            
        h, w = img.shape[:2]
        print(f"INFO:     [OCR] Image reçue : {os.path.basename(img_path)} ({w}x{h})")
        
        gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred  = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        print(f"INFO:     [OCR] Prétraitement CLAHE + Gaussien appliqué")
        return blurred

    def extract_text(self, img_np: np.ndarray) -> str:
        """Étape 2 — Extraction OCR"""
        # Detection auto du GPU
        use_gpu = torch.cuda.is_available()
        device_name = "cuda:0" if use_gpu else "cpu"
        
        print(f"INFO:     [OCR] EasyOCR initialisé sur {device_name}")
        
        start_time = time.time()
        # On initialise le reader ici pour pouvoir le libérer après
        reader = easyocr.Reader(['fr', 'en'], gpu=use_gpu)
        results = reader.readtext(img_np, detail=0, paragraph=True)
        
        raw_text = " ".join(results)
        duration = time.time() - start_time
        tokens_est = len(raw_text.split())
        
        print(f"INFO:     [OCR] Texte extrait ({tokens_est} tokens) en {duration:.1f}s")
        
        # Libération VRAM
        del reader
        if use_gpu:
            torch.cuda.empty_cache()
            print(f"INFO:     [VRAM] EasyOCR déchargé — VRAM libérée")
            
        return raw_text

    def predict_subject(self, text: str) -> str:
        """Étape 3 — Classification de la matière"""
        if not self.clf or not self.vectorizer:
            return "Cours"
            
        start_time = time.time()
        print(f"INFO:     [SVM] Vectorisation TF-IDF")
        
        text_vec = self.vectorizer.transform([text])
        label = self.clf.predict(text_vec)[0]
        
        # Calcul de confiance (optionnel si supporté par le modèle)
        conf_str = ""
        try:
            # decision_function gives scores, we can normalize slightly for logs
            confidence = self.clf.decision_function(text_vec).max()
            confidence_norm = 1 / (1 + np.exp(-confidence))
            conf_str = f" (confiance : {confidence_norm:.2f})"
        except:
            pass
            
        duration = time.time() - start_time
        # Normalisation robuste pour éviter les problèmes d'accents (NFC/NFD) et majuscules
        import unicodedata
        def normalize_str(s):
            s = str(s)
            s = unicodedata.normalize('NFD', s).encode('ascii', 'ignore').decode('utf-8')
            return s.strip()
            
        label = normalize_str(label)
        
        print(f"INFO:     [SVM] Prédiction : \"{label}\"{conf_str}")
        print(f"INFO:     [SVM] Temps de classification : {duration:.4f}s (CPU)")
        
        return label

    def generate_summary(self, text: str, subject: str) -> dict:
        """Étape 4 — Résumé LLM et génération du JSON"""
        print(f"INFO:     [LLM] Mode : Ollama local ({OLLAMA_MODEL})")
        print(f"INFO:     [LLM] Génération résumé \"{subject}\"...")
        
        prompt = f"""
        Tu es un assistant étudiant expert en {subject}. 
        Voici les notes extraites d'un tableau :
        ---
        {text}
        ---
        Génère UNIQUEMENT un JSON valide :
        {{
          "titre": "Titre du cours",
          "resume": "Résumé ADHD-friendly avec listes à puces Markdown",
          "definitions": ["Définition 1", "Définition 2"],
          "equations_cles": ["$equation1$", "$equation2$"]
        }}
        """
        
        start_time = time.time()
        try:
            response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
            raw = response['response']
            
            # Tentative de parsing JSON
            try:
                data = self._parse_json(raw)
                duration = time.time() - start_time
                print(f"INFO:     [LLM] JSON valide reçu en {duration:.1f}s")
                return data
            except:
                print(f"INFO:     [LLM] ⚠️ JSON invalide, tentative de correction...")
                fix_prompt = f"Corrige ce JSON suivant pour qu'il soit strictement valide et SANS TEXTE AUTOUR :\n{raw}"
                fix_resp = ollama.generate(model=OLLAMA_MODEL, prompt=fix_prompt)
                data = self._parse_json(fix_resp['response'])
                duration = time.time() - start_time
                print(f"INFO:     [LLM] JSON corrigé reçu en {duration:.1f}s")
                return data
        except Exception as e:
            print(f"INFO:     [LLM] ❌ Erreur : {e}")
            return {"titre": "Erreur", "resume": f"Erreur LLM : {e}"}

    def _parse_json(self, text):
        # Nettoyage des antislashs LaTeX qui cassent le JSON (ex: \Delta -> \\Delta)
        # On protège d'abord les vrais échappements JSON (\", \n, \t)
        text = text.replace('\\"', '___QUOTE___')
        text = text.replace('\\n', '___NL___')
        
        # On double tous les autres antislashs (LaTeX)
        text = text.replace('\\', '\\\\')
        
        # On restaure les échappements JSON
        text = text.replace('___QUOTE___', '\\"')
        text = text.replace('___NL___', '\\n')
        
        # Extract JSON from potential markdown code blocks
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return json.loads(text)

    def run_local(self, image_path):
        """Orchestration de la pipeline locale avec logs détaillés"""
        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return {"error": "Image illisible"}
            
        raw_text = self.extract_text(processed_img)
        if not raw_text.strip():
            return {"error": "Aucun texte détecté"}
            
        subject = self.predict_subject(raw_text)
        summary_data = self.generate_summary(raw_text, subject)
        
        # On fusionne pour garder la structure attendue par le reste de l'app
        return {
            "matiere": subject,
            "resume": summary_data.get("resume", ""),
            "titre": summary_data.get("titre", "Notes de cours"),
            "texte_brut": raw_text,
            "local_summary_json": summary_data
        }
