import cv2
import easyocr
import ollama
import os
import time

def preprocess_image(image_path):
    """
    Applies basic OpenCV filters to make whiteboard text pop out
    and reduce background glare/noise before OCR.
    """
    print("[1/3] Preprocessing image...")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"L'image {image_path} est introuvable.")

    img = cv2.imread(image_path)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur slightly to remove high-frequency noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding is great for whiteboards with uneven lighting
    thresh = cv2.adaptiveThreshold(
        blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    return thresh

def extract_text(preprocessed_img):
    """
    Uses EasyOCR to extract text from the processed numpy array.
    It will automatically use your GTX 1650 (CUDA) if PyTorch is configured correctly.
    """
    print("[2/3] Extracting text with EasyOCR (this might take a moment)...")
    
    # Initialize the reader with French and English
    reader = easyocr.Reader(['fr', 'en'], gpu=True) 
    
    # detail=0 returns just the text strings, not the bounding boxes
    results = reader.readtext(preprocessed_img, detail=0)
    
    extracted_text = " ".join(results)
    return extracted_text

def summarize_with_llm(text):
    """
    Sends the raw, messy OCR text to local Ollama (Llama 3.2)
    to clean it up and generate a structured summary.
    """
    print("[3/3] Generating structured summary with Llama 3.2...")
    
    system_prompt = (
        "Tu es un assistant pédagogique expert. "
        "Voici un texte extrait d'une photo de tableau blanc via OCR. "
        "Il contient probablement des fautes d'orthographe ou des mots coupés. "
        "Ta mission est de :\n"
        "1. Corriger silencieusement les erreurs de l'OCR.\n"
        "2. Structurer le contenu sous forme de notes de cours claires (avec des puces, des titres).\n"
        "3. Mettre en évidence les concepts clés."
    )
    
    try:
        response = ollama.chat(model='llama3.2', messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': f"Voici le texte brut :\n\n{text}"}
        ])
        return response['message']['content']
    except Exception as e:
        return f"Erreur de connexion à Ollama : {e}"

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    # TODO: Replace with the path to a test image from your dataset
    TEST_IMAGE_PATH = "data/raw/test_whiteboard_01.jpg" 
    
    start_time = time.time()
    
    try:
        # Step 1: Vision
        processed_img = preprocess_image(TEST_IMAGE_PATH)
        
        # Step 2: OCR
        raw_text = extract_text(processed_img)
        print("\n--- TEXTE BRUT (OCR) ---")
        print(raw_text)
        print("------------------------\n")
        
        # Step 3: NLP
        if raw_text.strip():
            summary = summarize_with_llm(raw_text)
            print("\n--- RÉSUMÉ STRUCTURÉ (LLAMA 3.2) ---")
            print(summary)
            print("------------------------------------\n")
        else:
            print("Aucun texte n'a pu être extrait de l'image.")
            
    except Exception as e:
        print(f"Une erreur est survenue : {e}")
        
    finally:
        elapsed = time.time() - start_time
        print(f"\nTemps d'exécution total : {elapsed:.2f} secondes.")