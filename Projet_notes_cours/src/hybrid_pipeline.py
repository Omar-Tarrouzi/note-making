from .router import get_routing_decision, is_internet_available
from .groq_client import GroqClient
from .local_pipeline import LocalPipeline
from .config import DRIVE_FOLDERS, DEFAULT_FOLDER_ID
import time

class HybridPipeline:
    def __init__(self):
        self.groq = GroqClient()
        self.local = LocalPipeline()

    async def process_image(self, image_path):
        decision = get_routing_decision()
        internet_ok = is_internet_available()
        
        print(f"INFO:     [ROUTING] Internet: {'OK' if internet_ok else 'OFF'} | Mode: {'Hybrid' if internet_ok else 'Local Only'}")
        
        # 1. On exécute TOUJOURS la pipeline locale (Robustesse + Distillation)
        local_result = self.local.run_local(image_path)
        
        if "error" in local_result:
            return local_result

        final_result = {
            "local": local_result,
            "source": "Hybrid (Ollama + Groq)" if internet_ok else "Local Only",
            "matiere": local_result["matiere"],
            "texte_brut": local_result["texte_brut"]
        }

        # 2. Si internet est disponible, on ajoute la puissance de Groq
        if internet_ok:
            # A. Groq Vision (Le résumé "Expert")
            print(f"INFO:     [GROQ] Initialisation de Groq Vision...")
            start_time_groq = time.time()
            groq_vision_result = self.groq.analyze_vision(image_path)
            duration_groq = time.time() - start_time_groq
            
            if groq_vision_result:
                print(f"INFO:     [GROQ] Analyse vision terminée en {duration_groq:.1f}s")
                final_result["groq_vision"] = groq_vision_result
                matiere_groq = groq_vision_result.get("matiere", final_result["matiere"])
                
                # Normalisation robuste
                import unicodedata
                matiere_groq = unicodedata.normalize('NFD', str(matiere_groq)).encode('ascii', 'ignore').decode('utf-8').strip()
                
                # FILTRE : On n'accepte que les matières connues
                if any(keyword in matiere_groq.lower() for keyword in ["analyse", "deep", "donnee"]):
                    final_result["matiere"] = matiere_groq
                else:
                    print(f"INFO:     [GROQ] Vision a renvoyé une matière trop générique (\"{matiere_groq}\"), conservation du label local.")
            
            # B. Groq Monitor & Teacher (Amélioration continue)
            print(f"INFO:     [MONITOR] Évaluation de la qualité locale...")
            quality_info = self.groq.monitor_local_result(local_result)
            if quality_info:
                score = quality_info.get('score_qualite', 0)
                print(f"INFO:     [MONITOR] Score : {score}/10")
                
                # Correction active de la matière si nécessaire
                corrigee = quality_info.get("matiere_corrigee")
                if corrigee and corrigee.lower() != local_result["matiere"].lower():
                    # FILTRE : On n'accepte que les corrections vers nos matières connues (Analyse ou Deep)
                    if any(keyword in corrigee.lower() for keyword in ["analyse", "deep", "donnee"]):
                        print(f"INFO:     [CURB] Correction de la matière : {local_result['matiere']} -> {corrigee}")
                        final_result["matiere"] = corrigee
                    else:
                        print(f"INFO:     [CURB] Rejet de la correction trop générique : \"{corrigee}\"")
                
                final_result["quality_score"] = score
                final_result["monitor_feedback"] = quality_info.get("critique")
            
            print(f"INFO:     [TEACHER] Distillation des données pour le dataset...")
            self.groq.teacher_annotate(local_result["texte_brut"], local_result["matiere"])
            print(f"INFO:     [SYSTEM] Pipeline hybride terminé.")

        # 3. Attribution du Folder ID (Fuzzy match pour n8n)
        matiere = final_result.get("matiere", "Cours")
        folder_id = DEFAULT_FOLDER_ID
        
        print(f"INFO:     [DRIVE] Matière à matcher : \"{matiere}\"")
        for key, fid in DRIVE_FOLDERS.items():
            print(f"DEBUG:    [DRIVE] Check \"{key.lower()}\" in \"{matiere.lower()}\"")
            if key.lower() in matiere.lower():
                folder_id = fid
                print(f"INFO:     [DRIVE] Match trouvé ! {key} -> {fid}")
                break
        
        if folder_id == DEFAULT_FOLDER_ID:
            print(f"INFO:     [DRIVE] Aucun match spécifique pour \"{matiere}\", dossier par défaut utilisé.")
            
        final_result["folder_id"] = folder_id
        return final_result
