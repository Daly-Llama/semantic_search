import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


# ----------------------
# Environment Variables
# ----------------------

# Directory variables
ROOT_DIR = Path(__file__).resolve().parents[1]
ARTICLE_DIR = ROOT_DIR / "data/articles"
EMBED_SAVE_DIR = ROOT_DIR / "data"
EMBED_SAVE_DIR.mkdir(parents=True, exist_ok=True)
ARTICLE_EMBED_FILE = EMBED_SAVE_DIR / "article_embeddings.jsonl"

# Model variables
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ----------------------
# Text extraction
# ----------------------

def load_sentence_transformer():
    return SentenceTransformer(MODEL_NAME)


def write_jsonl_line(path, record):
    """
    Writes a new JSONL line to the file at the specified path
    for the record
    """

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def extract_article_text(article_json):
    """
    Extracts the body fields of an article and returns it as a
    formatted string for use in embedding.
    """

    title = article_json['metadata']['title']
    article_text = f"{title}"

    # Iterate through the possible body fields and concat to the output text
    field_order = [
        'Issue/Question', 'Issue', 'Question',
        'Environment'
    ]
    for field in field_order:
        try:
            field_text = article_json['body'][field]
            article_text += f"\n\n{field}\n{field_text}"
        except KeyError:
            continue

    return article_text.strip()


def embed_articles(model):
    """
    Obtains the embeddings for any new KCS articles that haven't already
    been added to the ARTICLE_DIR and appends them to the ARTICLE_EMBED_FILE
    """

    for file in ARTICLE_DIR.glob("*.json"):

        # Get the embedding for the text of the article
        article_json = json.loads(file.read_text(encoding="utf-8"))
        article_id = article_json['id']
        article_text = extract_article_text(article_json)
        vector = model.encode(article_text).tolist()

        record = {
            'article_id': article_id,
            'embedding': vector
        }

        write_jsonl_line(ARTICLE_EMBED_FILE, record)

        if article_id.endswith("00"):
            print(f"Completed embeddings for {article_id}")


def main():

    # Overwrite existing embeddings file
    print("Clearing existing embeddings file...")
    ARTICLE_EMBED_FILE.write_text("")  #

    model = load_sentence_transformer()
    embed_articles(model)
    print('Article Embeddings complete.')


if __name__ == "__main__":
    main()