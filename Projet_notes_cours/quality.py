import pandas as pd
df = pd.read_csv("data/dataset_cours.csv")

# Regarde la longueur moyenne du texte par matière
print(df.groupby('label')['text'].apply(lambda x: x.str.len().mean()))

# Affiche 3 exemples de texte pour l'Exploration
print(df[df['label'] == 'Exploration de Données']['text'].head(3))