# Architecture du Pipeline Hybride & Distillation (SVM + Groq)

Ce document explique le fonctionnement du système de classification et d'amélioration continue du projet SmartNotes.

## 1. Architecture Globale : Le Modèle "Maître-Élève" (Teacher-Student)

Le projet utilise une architecture hybride pour concilier **vitesse locale** et **intelligence cloud** :

*   **L'Élève (SVM Local)** : Un modèle Scikit-Learn (SVM + TF-IDF) qui tourne instantanément sur votre machine. Il prédit la matière (`Analyse de Donnees` ou `Deep Learning`) à partir du texte extrait par EasyOCR.
*   **Le Maître (Groq / Llama 3)** : Un modèle LLM ultra-puissant utilisé via API. Il intervient pour surveiller l'Élève et améliorer ses connaissances au fil du temps.

---

## 2. Le Cycle de Classification (Inférence)

Lorsqu'une image est envoyée au pipeline :

1.  **Prédiction Locale (SVM)** : Le SVM donne une première estimation. C'est ultra-rapide (quelques millisecondes).
2.  **Surveillance (Groq Monitor)** : 
    *   Le texte brut et la prédiction locale sont envoyés à Groq.
    *   Groq analyse si la prédiction est cohérente (ex: si le texte parle de "Gradient Descent", la matière doit être "Deep Learning").
3.  **Correction (Curbing)** : 
    *   Si Groq détecte une erreur (ex: SVM dit "Mathematics" mais le texte est très spécifique), Groq impose la bonne matière (`matiere_corrigee`).
    *   C'est cette valeur corrigée qui est utilisée pour le PDF et pour choisir le dossier Google Drive.

---

## 3. Amélioration Continue (Training & Distillation)

Le système ne se contente pas de corriger les erreurs, il "apprend" de Groq pour devenir plus fort localement :

### Étape A : Annotation Automatique (Teacher-Annotate)
À chaque exécution, la fonction `teacher_annotate` de Groq génère une "vérité terrain" (Ground Truth). Même si le SVM s'est trompé, Groq fournit le label correct.

### Étape B : Constitution du Dataset
Le texte extrait et le label validé par Groq sont enregistrés dans `data/dataset_cours.csv`. Ce fichier devient votre base d'entraînement.

### Étape C : Ré-entraînement (Training)
Plus vous utilisez le bot, plus le fichier `dataset_cours.csv` grossit avec des exemples de haute qualité validés par Groq.
Pour mettre à jour le SVM local :
1. On charge le CSV.
2. On ré-entraîne le SVM sur ces nouvelles données.
3. Le SVM devient capable de prédire correctement ces cas tout seul, sans l'aide de Groq.

---

## 4. Avantages de cette approche

1.  **Robustesse** : Même si le modèle local est jeune, Groq assure que le résultat final est toujours correct.
2.  **Confidentialité & Coût** : À terme, le SVM devient assez bon pour fonctionner 100% hors-ligne (sans Groq) pour les matières courantes.
3.  **Auto-Labeling** : Vous n'avez pas besoin d'annoter manuellement des milliers d'images. Groq fait le travail ingrat d'annotation pour vous.

---

## 5. Visualisation du Flux dans le Terminal

*   `INFO: [SVM] Prédiction : "Deep Learning"` (L'élève répond)
*   `INFO: [MONITOR] Évaluation de la qualité...` (Le maître vérifie)
*   `INFO: [CURB] Correction : Mathématiques -> Deep Learning` (Le maître corrige)
*   `INFO: [TEACHER] Distillation des données...` (Le maître prépare la leçon pour le futur entraînement)
