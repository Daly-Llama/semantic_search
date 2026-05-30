import json
import numpy as np
from pathlib import Path
from result_explanation import live_explanation
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


#---------------------
# Set global variables
#---------------------

# Directory variables
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / 'data'
ARTICLE_EMBED_FILE = DATA_DIR / "article_embeddings.jsonl"

# Model parameters
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_NUM = 5


#---------------------
# Data parsing and embedding
#---------------------

def parse_incident_json(incident_json):
    """
    Extracts the Short Description and Description fields
    from an incident object.
    """
    short_description = incident_json.get('short_description', '')
    description = incident_json.get('description', '')
    incident_text = f'{short_description}\n\n{description}'.strip()
    return incident_text if incident_text else None


def get_incident_embeddings(incident_text, model):
    """Gets the embeddings for the text of an incident."""
    return model.encode(incident_text)


def get_article_embeddings_from_file():
    """
    Loads in the ARTICLE_EMBED_FILE and returns a list of all its article_ids
    and a numpy array with its embeddings.
    """
    article_ids = []
    vectors = []

    with ARTICLE_EMBED_FILE.open('r', encoding='utf-8') as f:

        for line in f:
            article_json = json.loads(line)
            article_id = article_json['article_id']
            vector = article_json['embedding']

            article_ids.append(article_id)
            vectors.append(vector)

    return article_ids, np.array(vectors, dtype=np.float32)


#---------------------
# Model components
#---------------------

def load_sentence_transformer():
    """Initiates a Sentence Transformer model"""
    return SentenceTransformer(MODEL_NAME)


def load_components():
    """Helper function to load all needed components"""
    model = load_sentence_transformer()
    article_ids, article_matrix = get_article_embeddings_from_file()
    return model, article_ids, article_matrix


#---------------------
# Similarity search
#---------------------

def get_top_k_articles(incident_vector, article_matrix, article_ids, top_k=TOP_K_NUM):
    """Returns the top K articles for the incident vector based on Cosine Similarity"""
    reshaped_incident_vector = incident_vector.reshape(1, -1)
    scores = cosine_similarity(reshaped_incident_vector, article_matrix)[0]
    ranked_scores = sorted(zip(article_ids, scores), key=lambda x: x[1], reverse=True)
    return ranked_scores[:top_k]


def search_incident(incident_json, model, article_embeddings, article_ids, top_k=TOP_K_NUM):
    """Calls all functions needed to perform the similarity search."""
    incident_text = parse_incident_json(incident_json)
    if not incident_text:
        return []

    incident_vector = get_incident_embeddings(incident_text, model)

    return get_top_k_articles(incident_vector, article_embeddings, article_ids, top_k=TOP_K_NUM)


def live_search(incident_text, top_k=TOP_K_NUM):
    """Runs a live search using incident text."""

    if not incident_text:
        return []

    model = load_sentence_transformer()
    article_ids, article_embeddings = get_article_embeddings_from_file()

    incident_vector = get_incident_embeddings(incident_text, model)
    return get_top_k_articles(incident_vector, article_embeddings, article_ids, top_k)


# ----------------
# Main function
# ----------------

def main():

    short_description = input("Short Description: " )
    description = input("Detailed Description: ")
    incident_text = f'{short_description}\n\n{description}'

    results = live_search(incident_text)
    transformer = load_sentence_transformer()
    explanation = live_explanation(incident_text, results, transformer)

    print(explanation)


if __name__ == "__main__":
    main()