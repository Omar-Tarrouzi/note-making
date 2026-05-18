import pandas as pd
import pickle
import os
import re
from sklearn.model_selection import train_test_split, cross_val_score # Ajouté ici
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

# Chemins
CSV_FILE = "data/dataset_cours.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.pkl")

def clean_text(text):
    """ Supprime le bruit OCR (chiffres, symboles, textes trop courts) """
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = ' '.join([w for w in text.split() if len(w) > 2])
    return text

def train():
    if not os.path.exists(CSV_FILE):
        print("Erreur : Le fichier CSV est introuvable.")
        return

    # 1. Chargement et Nettoyage
    df = pd.read_csv(CSV_FILE)
    df['text_clean'] = df['text'].apply(clean_text)
    print(f"--- Analyse de {len(df)} échantillons ---")

    # 2. Division Stratifiée
    X_train, X_test, y_train, y_test = train_test_split(
        df['text_clean'], 
        df['label'], 
        test_size=0.20, 
        random_state=42,
        stratify=df['label']
    )

    # 3. Vectorisation
    fr_stop = ['ce', 'cette', 'un', 'une', 'le', 'la', 'les', 'et', 'est', 'pour', 'dans', 'des', 'du']
    custom_stop_words = list(ENGLISH_STOP_WORDS) + fr_stop

    vectorizer = TfidfVectorizer(
        max_features=1000, 
        ngram_range=(1, 3), 
        analyzer='char_wb' 
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4. Entraînement
    clf = LinearSVC(dual=False, class_weight='balanced', C=0.5, random_state=42)
    clf.fit(X_train_vec, y_train)

    # --- NOUVEAU : CROSS-VALIDATION (Placée ici !) ---
    # On utilise X_train_vec pour valider sur les données d'entraînement
    cv_scores = cross_val_score(clf, X_train_vec, y_train, cv=3) # cv=3 car le dataset est petit
    print(f"\n📈 Validation Croisée (Stabilité) : {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*200:.2f}%)")

    # 5. Évaluation sur le set de Test
    y_pred = clf.predict(X_test_vec)
    print("\n--- RÉSULTATS SUR SET DE TEST ---")
    print(f"Précision (Accuracy) : {accuracy_score(y_test, y_pred)*100:.2f}%")
    print("\nDétails par catégorie :")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 6. Sauvegarde
    if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump((vectorizer, clf), f)
    
    print(f"\n[SUCCÈS] Modèle sauvegardé dans {MODEL_PATH}")

if __name__ == "__main__":
    train()