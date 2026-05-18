import os
import base64
import requests
import json
import re
from .config import GROQ_API_KEY, GROQ_VISION_MODEL, GROQ_TEXT_MODEL, DATASET_CSV

class GroqClient:
    def __init__(self):
        self.api_key = GROQ_API_KEY
        self.url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _encode_image(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def analyze_vision(self, image_path):
        """Path 'OUI' : Groq Vision (OCR + Résumé)"""
        print(f"👁️ Groq Vision : Analyse de {image_path}")
        image_b64 = self._encode_image(image_path)
        
        prompt = (
            "Tu es un professeur expert et un vulgarisateur de génie (style 3Blue1Brown/Feynman). Analyse ce tableau de cours.\n"
            "Génère un contenu pédagogique, clair et structuré, spécialement pensé pour être 'Ultra-ADHD Friendly' :\n"
            "- Pédagogie : Utilise des analogies simples de la vie réelle pour expliquer les concepts complexes.\n"
            "- Structure : Utilise ABONDAMMENT les listes à puces (bullet points) et des phrases courtes pour aérer le texte.\n"
            "- Équations cool : Rends les équations mathématiques limpides en expliquant la signification de CHAQUE symbole sous l'équation.\n"
            "- Schémas & Graphes : Sois PROACTIF. Si tu détectes un schéma, RECRÉE-LE. Si le contenu est complexe mais sans schéma, CRÉE une mindmap, un diagramme de flux ou un graphe de concepts en code TikZ LaTeX pour illustrer les relations logiques.\n"
            "- Noeuds explicatifs : Utilise des diagrammes à blocs TikZ pour expliquer les processus (ex: pipeline de données, couches d'un réseau de neurones).\n"
            "- Formatage : Utilise la syntaxe Markdown pour le texte (**gras**). Pour TOUTES les formules et symboles mathématiques (même isolés), utilise strictement les balises $...$ (ex: $E=mc^2$, la variable $x_1$).\n"
            "ATTENTION CRITIQUE : Tu dois échapper tous les antislashs LaTeX dans la chaîne JSON (ex: utilisez \\\\frac au lieu de \\frac).\n"
            "Retourne UNIQUEMENT un objet JSON valide :\n"
            "{\n"
            '  "matiere": "Nom de la matière (uniquement \'Deep Learning\' ou \'Analyse de Donnees\')",\n'
            '  "niveau": "Niveau académique",\n'
            '  "titre_seance": "Titre engageant",\n'
            '  "concepts": ["**Concept 1** : Explication claire avec $x_i$...", "**Concept 2**..."],\n'
            '  "equations_cles": ["E = mc^2", "\\\\frac{d}{dt} = 0"],\n'
            '  "explications": [{"concept": "Nom du concept", "explication": "Explication avec listes à puces Markdown, analogies, et maths inline $...$"}],\n'
            '  "schemas": [{"code_tikz": "Code TikZ complet (tikzpicture environment ONLY, NO preamble)", "breakdown": "Explication étape par étape du schéma"}],\n'
            '  "texte_brut": "Tout le texte brut"\n'
            "}"
        )

        payload = {
            "model": GROQ_VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    ],
                }
            ],
            "max_tokens": 1800,
            "temperature": 0.2,
        }

        try:
            response = requests.post(self.url, headers=self.headers, json=payload, timeout=60)
            if response.status_code == 200:
                content = response.json()["choices"][0]["message"]["content"]
                return self._parse_json(content)
            else:
                print(f"❌ Erreur Groq Vision : {response.text}")
                return None
        except Exception as e:
            print(f"❌ Erreur technique Groq Vision : {e}")
            return None

    def monitor_local_result(self, local_data, image_path=None):
        """Groq Monitor : Valide le résultat local et donne un score de qualité."""
        print("🔍 Groq Monitor : Validation du résultat local...")
        
        prompt = f"""
        Voici le résultat généré par un système local (OCR + SVM + Ollama) :
        Matière prédite localement : {local_data.get('matiere')}
        Texte brut extrait : {local_data.get('texte_brut', '')[:1500]}
        Résumé généré : {local_data.get('resume', '')[:1000]}
        
        Évalue la qualité de ce résultat. Si la matière prédite est fausse ou imprécise au vu du texte brut, propose une correction.
        IMPORTANT : Les matières autorisées sont uniquement "Deep Learning" et "Analyse de Donnees". Ne propose pas de termes génériques comme "Mathématiques" ou "Informatique".
        Retourne UNIQUEMENT un JSON avec :
        {{
          "score_qualite": (0 à 10),
          "matiere_corrigee": "Nom de la matière (Deep Learning ou Analyse de Donnees)",
          "critique": "Brève analyse de la précision",
          "corrections": "Suggestions si nécessaire"
        }}
        """
        
        payload = {
            "model": GROQ_TEXT_MODEL,
            "messages": [
                {"role": "system", "content": "Tu es un superviseur académique. Tu dois classer les cours UNIQUEMENT dans l'une de ces deux catégories : 'Deep Learning' ou 'Analyse de Donnees'. Toute autre catégorie est interdite."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0,
        }

        try:
            response = requests.post(self.url, headers=self.headers, json=payload, timeout=30)
            if response.status_code == 200:
                return self._parse_json(response.json()["choices"][0]["message"]["content"])
            return None
        except:
            return None

    def teacher_annotate(self, raw_text, matiere_predite, image_path=None):
        """Groq Teacher : Annote et distille pour améliorer le SVM local."""
        print("👨‍🏫 Groq Teacher : Distillation des données pour le SVM...")
        
        # On demande à Groq de confirmer la matière pour enrichir le dataset
        prompt = f"""
        Texte OCR : {raw_text}
        Matière détectée localement : {matiere_predite}
        
        Confirme la matière exacte. Réponds juste le nom de la matière (ex: Deep Learning, Analyse de Données, etc.).
        """
        
        payload = {
            "model": GROQ_TEXT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }

        try:
            response = requests.post(self.url, headers=self.headers, json=payload, timeout=20)
            if response.status_code == 200:
                matiere_corrigee = response.json()["choices"][0]["message"]["content"].strip()
                # Sauvegarde pour futur entraînement (Distillation)
                self._save_to_dataset(raw_text, matiere_corrigee)
                return matiere_corrigee
            return matiere_predite
        except:
            return matiere_predite

    def _parse_json(self, text):
        clean = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if not match:
            return None

        json_str = match.group()

        # Attempt 1: Try parsing as-is
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Attempt 2: Fix unescaped backslashes from LaTeX
        # Strategy: replace single backslash NOT already doubled, but preserve JSON escapes
        try:
            # First, protect valid JSON escape sequences
            protected = json_str
            protected = protected.replace('\\n', '\x00NEWLINE\x00')
            protected = protected.replace('\\t', '\x00TAB\x00')
            protected = protected.replace('\\"', '\x00QUOTE\x00')
            protected = protected.replace('\\\\', '\x00DBLBACK\x00')

            # Now double-escape all remaining lone backslashes (LaTeX commands)
            protected = protected.replace('\\', '\\\\')

            # Restore protected JSON escape sequences
            protected = protected.replace('\x00NEWLINE\x00', '\\n')
            protected = protected.replace('\x00TAB\x00', '\\t')
            protected = protected.replace('\x00QUOTE\x00', '\\"')
            protected = protected.replace('\x00DBLBACK\x00', '\\\\')

            return json.loads(protected)
        except json.JSONDecodeError:
            pass

        # Attempt 3: Extract fields manually with regex as last resort
        try:
            result = {}
            for key in ["matiere", "niveau", "titre_seance", "texte_brut"]:
                m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', json_str)
                if m:
                    result[key] = m.group(1)

            for key in ["concepts", "equations_cles"]:
                m = re.search(rf'"{key}"\s*:\s*\[(.*?)\]', json_str, re.DOTALL)
                if m:
                    items = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
                    result[key] = items

            m = re.search(r'"explications"\s*:\s*\[(.*?)\]', json_str, re.DOTALL)
            if m:
                concepts = re.findall(r'"concept"\s*:\s*"((?:[^"\\]|\\.)*)"', m.group(1))
                expls = re.findall(r'"explication"\s*:\s*"((?:[^"\\]|\\.)*)"', m.group(1))
                result["explications"] = [
                    {"concept": c, "explication": e}
                    for c, e in zip(concepts, expls)
                ]

            m = re.search(r'"schemas"\s*:\s*\[(.*?)\]', json_str, re.DOTALL)
            if m:
                code_tikz = re.findall(r'"code_tikz"\s*:\s*"((?:[^"\\]|\\.)*)"', m.group(1))
                breakdowns = re.findall(r'"breakdown"\s*:\s*"((?:[^"\\]|\\.)*)"', m.group(1))
                result["schemas"] = [
                    {"code_tikz": c, "breakdown": b}
                    for c, b in zip(code_tikz, breakdowns)
                ]

            if result:
                print("⚠️ JSON parsé via extraction regex (fallback).")
                return result
        except Exception:
            pass

        print("❌ Impossible de parser le JSON Groq.")
        return None

    def _save_to_dataset(self, text, label):
        """Ajoute l'échantillon au CSV pour ré-entraîner le SVM plus tard."""
        import pandas as pd
        new_data = pd.DataFrame([{"text": text, "label": label}])
        if os.path.exists(DATASET_CSV):
            new_data.to_csv(DATASET_CSV, mode='a', header=False, index=False)
        else:
            new_data.to_csv(DATASET_CSV, index=False)
        print(f"📝 Donnée distillée et sauvegardée dans le dataset ({label}).")
