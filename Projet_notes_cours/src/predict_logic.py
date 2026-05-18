import ollama

def predict_course(text):
    """
    Utilise Llama 3.2 pour classifier le cours entre DEUX catégories uniquement.
    Le Traitement du Signal est inclus dans l'Analyse de Données.
    """
    if not text.strip():
        return "Texte vide"

    prompt = f"""
    Analyse le texte suivant extrait d'un OCR de tableau blanc. 
    Détermine s'il s'agit d'un cours de "Deep Learning" ou de "Analyse de Données".
    
    CONSIGNES DE CLASSIFICATION :
    1. Deep Learning : Cherche des mots comme Perceptron, MLP, neurones, couches, backpropagation, activation, ReLU, CNN, RNN, gradient.
    2. Analyse de Données : Cherche des mots liés aux stats OU au signal comme Fourier, DFT, sinus, cosinus, fréquence, pi, corrélation, outliers, pandas, moyenne.

    Texte à analyser : 
    ---
    {text}
    ---

    Réponds uniquement par "Deep Learning" ou "Analyse de Données".
    """
    
    try:
        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
        prediction = response['message']['content'].strip()
        
        # Normalisation pour garantir un retour propre
        if "Deep" in prediction or "Learning" in prediction:
            return "Deep Learning"
        else:
            # Par défaut, tout ce qui n'est pas DL (incluant le signal) va ici
            return "Analyse de Données"
            
    except Exception as e:
        print(f"Erreur classification Llama : {e}")
        return "Erreur"