import json
import spacy
from pathlib import Path
# from semantic_search import load_components
# from semantic_search import parse_incident_json
# from semantic_search import search_incident
from sentence_transformers.util import cos_sim


# -------------------
# Global Variables
# -------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / 'data'
ARTICLE_DIR = DATA_DIR / 'articles'
INCIDENT_DIR = DATA_DIR / 'incidents'

SPACY_MODEL = "en_core_web_sm"
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------
# Text extraction
# ---------------

def extract_article_text(article_json):
    """
    Extracts the body fields of an article and returns it as a formatted string.
    """

    title = article_json['metadata']['title']
    article_text = f"{title}"

    # Iterate through the possible body fields and concat to the output text
    field_order = [
        'Issue/Question', 'Issue', 'Question', 'Environment',
        'Cause', 'Answer', 'Resolution'
    ]
    for field in field_order:
        try:
            field_text = article_json['body'][field]
            article_text += f"\n\n{field_text}"
        except KeyError:
            continue

    return article_text.strip().replace('\n', '.\n').replace('..', '.')


# -------------------
# spaCy overlap extraction
# -------------------

def load_spacy_model(model=SPACY_MODEL):
    """Returns a spaCy model"""
    return spacy.load(model)


def get_shared_lemmas(incident_document, article_document):
    """
    Gets the lemmas that appear in both the incident text and the article text.

    :param incident_document: spaCy document with Incident text
    :param article_document: spaCy document with Article text
    :return: a set of lemmas that appear in both documents
    """

    # Extract the lemmas from the documents without punctuation and stopwords
    incident_lemmas = {
        t.lemma_.lower() for t in incident_document
        if t.is_alpha and not t.is_stop
    }

    article_lemmas = {
        t.lemma_.lower() for t in article_document
        if t.is_alpha and not t.is_stop
    }

    shared_lemmas = incident_lemmas & article_lemmas

    return shared_lemmas


def get_shared_entities(incident_document, article_document):
    """
    Gets named entities that appear in both the incident text and the article text.

    :param incident_document: spaCy document with Incident text
    :param article_document: spaCy document with Article text
    :return: a set of named entities that appear in both documents
    """

    incident_entities = {e.text.strip().lower() for e in incident_document.ents}
    article_entities = {e.text.strip().lower() for e in article_document.ents}

    shared_entities = incident_entities & article_entities

    return shared_entities


def get_shared_noun_chunks(incident_document, article_document, min_chunk_size=2):
    """
    Gets noun chunks that appear in both the incident text and the article text.

    :param incident_document: spaCy document with Incident text
    :param article_document: spaCy document with Article text
    :param min_chunk_size: integer for the smallest allowed size for chunks
            Default = 2 in order to remove more noise
    :return: a set of noun chunks that appear in both documents
    """

    incident_chunks = {
        c.text.lower() for c in incident_document.noun_chunks
        if len(c.text.split()) >= min_chunk_size
    }

    article_chunks = {
        c.text.lower() for c in article_document.noun_chunks
        if len(c.text.split()) >= min_chunk_size
    }

    shared_chunks = incident_chunks & article_chunks

    return shared_chunks


def get_spacy_overlap(incident_document, article_document):
    """
    Retrieves the overlapping text between the incident and the article text

    :param incident_document: spaCy document of incident text
    :param article_document: spaCy document of knowledge article text
    :return: a dictionary with the overlapping lemmas, entities, and noun chunks
    """

    return {
        'lemmas': get_shared_lemmas(incident_document, article_document),
        'entities': get_shared_entities(incident_document, article_document),
        'noun_chunks': get_shared_noun_chunks(incident_document, article_document)
    }


# ---------------
# Sentence similarity and explanation
# ---------------

def get_sentence_similarity(incident_document, article_document, transformer):
    """
    Gets the similarity scores between all sentences in an incident and all
    sentences in a knowledge article.

    :param incident_document: a spaCy document for an Incident
    :param article_document: a spaCy document for a Knowledge Article
    :param transformer: a Sentence Transformer model
    :return: a sorted list of tuples, where each tuple represents 2 pairs of
            sentences and their similarity scores
    """

    # Extract sentences
    incident_sentences = [s.text.strip() for s in incident_document.sents if s.text.strip()]
    article_sentences = [s.text.strip() for s in article_document.sents if s.text.strip()]

    # Convert sentences to embeddings
    incident_embeddings = transformer.encode(incident_sentences)
    article_embeddings = transformer.encode(article_sentences)

    # get cosine similarity between the embeddings

    sentence_similarities = []

    for i, inc_embedding in enumerate(incident_embeddings):
        for j, art_embedding in enumerate(article_embeddings):

            similarity = cos_sim(inc_embedding, art_embedding).item()
            sentence_similarities.append(
                (incident_sentences[i], article_sentences[j], similarity)
            )

    sentence_similarities.sort(key=lambda x: x[2], reverse=True)

    return sentence_similarities


def get_explanations(incident_text, ranked_results, transformer, nlp):
    """
    Generates the full set of explanations for an incident and its ranked results

    :param incident_text: text string of an incident
    :param ranked_results: output of semantic_search.search_incident
    :param transformer:
    :param nlp: a spaCy object
    :return: a list with key/value pairs for the similarity, spacy overlap,
            and sentence similarities.
    """

    explanations = []

    incident_document = nlp(incident_text)

    for kb, score in ranked_results:

        # Get the article text and conver to a spaCy document
        article_path = ARTICLE_DIR / f'{kb}.json'
        article_json = json.loads(article_path.read_text())
        article_text = extract_article_text(article_json)
        article_document = nlp(article_text)

        # Get the spaCy overlap
        spacy_overlap = get_spacy_overlap(incident_document, article_document)

        # Get sentence similarities
        sentence_similarity = get_sentence_similarity(
            incident_document, article_document, transformer
        )

        explanations.append({
            "number": kb,
            "similarity": score,
            "overlap": spacy_overlap,
            "sentences": sentence_similarity
        })

    return explanations


# -------------------
# Formatting functions
# -------------------

def format_spacy_overlap(overlap_obj):
    """
    Formats the spaCy output for human readability

    :param overlap_obj: the "overlap" value from get_explanations
    :return: a formatted string
    """

    fmt_lemmas = 'Shared lemmas: ' + ', '.join(overlap_obj['lemmas'])
    fmt_entities = 'Shared entities: ' + ', '.join(overlap_obj['entities'])
    fmt_chunks = 'Shared noun chunks: ' + ', '.join(overlap_obj['noun_chunks'])

    return f'{fmt_lemmas}\n{fmt_entities}\n{fmt_chunks}'


def format_sentence_matches(sentences, top_n=3):
    """
    Formats the similar sentences

    :param sentences: the "sentences" value from get_explanations
    :param top_n: the number of sentences to return
    :return: a string with the formatted sentences
    """


    output_string = 'Strongest Sentence Matches:\n'

    for index, sentence_match in enumerate(sentences[:top_n]):
        output_string += (
            f'Sentence Match # {index + 1}\n' 
            f'Incident: {sentence_match[0]}\n'
            f'Article: {sentence_match[1]}\n'
            f'Similarity: {sentence_match[2]:.2%}\n\n'
        )

    return  output_string



def format_explanations(explanations_object, top_n=3):
    """
    Formats all explanations into a readable string

    :param explanations_object: output of get_explanations
    :param top_n: the number of top sentences to return
    :return: a string with the formatted explanation text
    """

    sorted_explanations = sorted(explanations_object, key=lambda x: x['similarity'], reverse=True)

    formatted_explanations = ''

    for explanation in sorted_explanations[:top_n]:

        fmt_similarity = f"{explanation['number']} - Similarity: {explanation['similarity']:.2%}"
        fmt_overlap = format_spacy_overlap(explanation['overlap'])
        fmt_sentences = format_sentence_matches(explanation['sentences'])

        formatted_explanations += (
            f'{fmt_similarity}\n\n'
            f'{fmt_overlap}\n\n'
            f'{fmt_sentences}\n'
            f'{"-" * 60}\n'
        )

    return formatted_explanations


def live_explanation(incident_text, live_results, transformer):
    """
    Runs the full explanation layer on a live incident

    :param incident_text: the text of an incident
    :param live_results: the output of semantic_search.live_search
    :param transformer: a sentence transformer object
    :return: a formatted string to explain the similarity score
    """

    nlp = load_spacy_model(SPACY_MODEL)
    explanations = get_explanations(incident_text, live_results, transformer, nlp)
    return format_explanations(explanations)


# ---------------
# Main function
# ---------------

def main():
    pass


if __name__ == "__main__":
    main()