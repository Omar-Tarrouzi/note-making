import asyncio
from bot_telegram import process_image_pipeline, generate_latex_summary
from pdf_generator import generate_pdf

async def test():
    # Test avec une image
    image_path = r"C:\Users\loukh\Documents\4IA-S8\PFA\note-making\Projet_notes_cours\data\raw_DL\ta_image.jpg"
    
    # Pipeline complet
    matiere, latex_summary, raw_text = await process_image_pipeline(image_path)
    
    print("\n" + "="*50)
    print(f"Matière: {matiere}")
    print("="*50)
    print("Résumé LaTeX généré:")
    print(latex_summary[:500])
    
    # Génération du PDF
    pdf = generate_pdf(matiere, raw_text, latex_summary, "test_output")
    print(f"\nPDF généré: {pdf}")

asyncio.run(test())