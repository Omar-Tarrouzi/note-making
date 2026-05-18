import os
import uuid
import shutil
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from .config import OUTPUTS_DIR, DATA_RAW_DIR
from .hybrid_pipeline import HybridPipeline
from .pdf_generator import build_latex, compile_latex_to_pdf

# ========================
# INIT
# ========================
app = FastAPI(title="AI Note Generator API for n8n")

print("⏳ Initialisation du pipeline hybride...")
pipeline = HybridPipeline()
print("✅ Pipeline chargé !")

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(DATA_RAW_DIR, exist_ok=True)


# ========================
# HELPERS
# ========================
def save_latex(data: dict, request_id: str) -> str:
    timestamp = datetime.now().strftime("%H%M%S")
    filename = os.path.join(OUTPUTS_DIR, f"Notes_{request_id}_{timestamp}.tex")
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(build_latex(data))
        
    return filename


# ========================
# MAIN API ENDPOINT
# ========================
@app.post("/process-image")
async def process_image(file: UploadFile = File(...)):
    """
    Endpoint à appeler depuis n8n (HTTP Request Node).
    Prend une image form-data et renvoie le fichier PDF généré.
    """
    # 1. Générer un ID unique pour éviter les collisions de fichiers (très important pour n8n)
    request_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    image_path = os.path.join(DATA_RAW_DIR, f"input_{request_id}{ext}")

    try:
        # 2. Sauvegarder l'image reçue
        contents = await file.read()
        with open(image_path, "wb") as f:
            f.write(contents)

        # 3. Exécuter le pipeline IA
        analysis = await pipeline.process_image(image_path)

        if not analysis or "error" in analysis:
            return JSONResponse(
                status_code=400,
                content={"error": analysis.get("error", "Pipeline failed")}
            )

        # 4. Générer le fichier LaTeX
        tex_path = save_latex(analysis, request_id)

        # 5. Compiler en PDF
        pdf_path = compile_latex_to_pdf(tex_path)

        if not pdf_path or not os.path.exists(pdf_path):
            return JSONResponse(
                status_code=500,
                content={"error": "La compilation du PDF a échoué."}
            )

        # 6. Renvoyer le FICHIER BINAIRE PDF à n8n
        headers = {
            "X-AI-Source": analysis.get("source", "unknown"),
            "X-AI-Matiere": analysis.get("matiere", "unknown").encode('ascii', 'ignore').decode(),
            "X-AI-Score": str(analysis.get("quality_score", "N/A")),
            "X-AI-Folder-ID": analysis.get("folder_id", "")
        }
        print(f"INFO:     [API] Headers envoyés : {headers}")
        
        return FileResponse(
            path=pdf_path,
            filename=f"Note_{request_id}.pdf",
            media_type="application/pdf",
            headers=headers
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
    finally:
        # Optionnel: nettoyer l'image d'entrée après traitement
        # if os.path.exists(image_path): os.remove(image_path)
        pass


# ========================
# HEALTH CHECK
# ========================
@app.get("/health")
def health_check():
    return {"status": "online", "message": "API is ready for n8n"}


# ========================
# RUN SERVER
# ========================
if __name__ == "__main__":
    import uvicorn
    # Lancement sur 0.0.0.0 pour être accessible par n8n (Docker ou réseau local)
    uvicorn.run(app, host="0.0.0.0", port=8000)