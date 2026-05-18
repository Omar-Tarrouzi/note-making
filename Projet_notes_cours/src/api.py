from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import os
import shutil
import uuid
from .hybrid_pipeline import HybridPipeline
from .pdf_generator import generate_full_pdf
from .config import DATA_RAW_DIR, OUTPUTS_DIR

app = FastAPI(
    title="SmartNotes API", 
    description="Microservice de transformation de photos de tableaux en notes PDF structurées 'ADHD-Friendly'"
)

# Initialisation globale du pipeline (charge les modèles en VRAM/RAM une seule fois)
print("⏳ Initialisation du pipeline SmartNotes...")
pipeline = HybridPipeline()
print("✅ Pipeline prêt !")

@app.post("/process-note")
async def process_note(file: UploadFile = File(...)):
    """
    Endpoint principal : reçoit une image et renvoie un PDF structuré.
    """
    # 1. Validation du type de fichier
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Fichier invalide. Veuillez envoyer une image (JPG, PNG).")

    # 2. Sauvegarde temporaire du fichier entrant
    unique_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    temp_image_path = os.path.join(DATA_RAW_DIR, f"api_{unique_id}{ext}")
    
    with open(temp_image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 3. Exécution de la pipeline (OCR -> Classification -> Résumé)
        print(f"🔍 Traitement de l'image API : {file.filename}")
        analysis = pipeline.process_image(temp_image_path)
        
        if not analysis or "error" in analysis:
            error_msg = analysis.get("error", "Échec de l'analyse IA.")
            raise HTTPException(status_code=500, detail=error_msg)

        # 4. Génération du PDF avec le template ADHD-Friendly
        output_base_name = f"Note_{unique_id}"
        pdf_path = generate_full_pdf(analysis, output_base_name)

        if not pdf_path or not os.path.exists(pdf_path):
            raise HTTPException(status_code=500, detail="Erreur lors de la génération du PDF LaTeX.")

        # 5. Envoi du fichier PDF au client avec les headers pour n8n
        headers = {
            "X-AI-Source": analysis.get("source", "unknown"),
            "X-AI-Matiere": analysis.get("matiere", "unknown").encode('ascii', 'ignore').decode(),
            "X-AI-Score": str(analysis.get("quality_score", "N/A")),
            "X-AI-Folder-ID": analysis.get("folder_id", "")
        }
        print(f"INFO:     [API] Headers envoyés : {headers}")

        return FileResponse(
            path=pdf_path,
            filename=f"Note_Cours_{unique_id}.pdf",
            media_type="application/pdf",
            headers=headers
        )

    except Exception as e:
        print(f"❌ Erreur API : {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")
    
    finally:
        # Optionnel : On peut garder l'image pour le dataset ou la supprimer
        # os.remove(temp_image_path)
        pass

@app.get("/health")
def health():
    """Vérifie que le service et les modèles sont opérationnels."""
    return {
        "status": "online",
        "models_loaded": pipeline is not None,
        "device": "GPU" if hasattr(pipeline.local, 'reader') and pipeline.local.reader.device == 'cuda' else "CPU"
    }

if __name__ == "__main__":
    import uvicorn
    # Lancement du serveur sur le port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
