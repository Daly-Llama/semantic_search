import json
import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from semantic_search import (
    get_top_k_articles,
    get_article_embeddings_from_file,
    load_sentence_transformer,
    parse_incident_json
)


# -----------------
# Global variables
#------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
INCIDENT_DIR = ROOT_DIR / 'data/incidents'


# -----------------
# Incident loading & embedding
# -----------------

def load_incident_jsons(directory):
    """
    Loads the incidents in the directory and returns their ids, text,
    and the correct KB article to resolve it.
    """

    incident_ids = []
    incident_text = []
    correct_articles = []

    for file in Path(directory).glob('*.json'):
        incident_json = json.loads(file.read_text(encoding="utf-8"))
        parsed_json = parse_incident_json(incident_json)

        if parsed_json:
            incident_ids.append(incident_json.get('number'))
            incident_text.append(parsed_json)
            correct_articles.append(incident_json.get('correct_kb'))

    return incident_ids, incident_text, correct_articles


def embed_incident_texts(model, text_list, batch_size=32):
    """Returns the embeddings for the text of the incidents"""
    return model.encode(text_list, batch_size=batch_size)


# ------------------
# Retrieval
# __________________

def perform_retrieval_for_incidents(incident_embeddings, article_embeddings, article_ids, top_k=5):
    """
    Retrieves the top K articles for many incident embeddings.

    :param incident_embeddings: a list of incident embeddings
    :param article_embeddings: a list of article embeddings
    :param article_ids: list of the KB numbers for the articles
    :param top_k: number of top matches to retrieve
    :return:
    """

    retrievals = []

    for vector in incident_embeddings:
        top_k_matches = get_top_k_articles(vector, article_embeddings, article_ids, top_k)
        retrievals.append(top_k_matches)

    return retrievals


# ------------------
# Compute retrieval metrics
# ------------------

def get_rank_position(correct_article, ranked_results):
    """
    Returns the index position of the correct article within the ranked results

    :param correct_article: string for the correct KB Article number
    :param ranked_results: output of semantic_search.get_top_k_articles
    :return: an integer for the index of the correct article
    """

    try:
        article_numbers = [kb for kb, score in ranked_results]
        return article_numbers.index(correct_article)

    except ValueError:
        return None


def calculate_recall_at_k(rank, k):
    """
    Computes Recall@K for a single query
    :param rank: the index position of the correct item
    :param k: the cutoff for K
    :return: 1 if the correct item is in the top K, otherwise 0
    """
    if rank is not None and rank < k:
        return 1
    else:
        return 0


def calculate_mrr_at_k(rank):
    """
    Computes the Reciprocal Rank for a single query
    :param rank: the index position of the correct item
    :return: the reciprocal rank, or 0 if the correct item wasn't retrieved
    """
    if rank is None:
        return 0
    return 1 / (rank + 1)


def calculate_ndcg_at_k(rank, k):
    """
    Computes nDCG@K for a single query
    :param rank: the index position of the correct item
    :param k:the cutoff for K
    :return: the nDCG score, or 0 if the item isn't retrieved
    """
    if rank is None or rank >= k:
        return 0

    return 1 / math.log2(rank + 2)


# -----------------
# Evaluation wrapper
# -----------------

def evaluate_searches(directory, k_values):
    """
    Runs all evaluation functions for a series of incidents

    :param directory: a string representing the directory of incidents
    :param k_values: a list of the values of K to assess
    :return: the Recall, MRR, and nDCG values
    """

    # Load the incident & article data
    incident_ids, incident_text, correct_articles = load_incident_jsons(directory)
    model = load_sentence_transformer()
    incident_embeddings = embed_incident_texts(model, incident_text)
    article_ids, article_embeddings = get_article_embeddings_from_file()

    # Perform retrievals
    retrievals = perform_retrieval_for_incidents(
        incident_embeddings,
        article_embeddings,
        article_ids,
        top_k=max(k_values)
    )

    all_recalls = {k: [] for k in k_values}
    all_mrrs = []
    all_ndcgs = {k: [] for k in k_values}

    for correct_article, rankings in zip(correct_articles, retrievals):
        rank = get_rank_position(correct_article, rankings)
        all_mrrs.append(calculate_mrr_at_k(rank))

        for k in k_values:

            all_recalls[k].append(calculate_recall_at_k(rank, k=k))
            all_ndcgs[k].append(calculate_ndcg_at_k(rank, k))

    mean_recall = {k: np.mean(vals) for k, vals in all_recalls.items()}
    mean_ndcg = {k: np.mean(vals) for k, vals in all_ndcgs.items()}
    mean_mrr = np.mean(all_mrrs)

    return mean_recall, mean_mrr, mean_ndcg


# ---------------
# Plots and Tables
# ---------------

def plot_recall_and_ndcg(k_values, recall_dict, ndcg_dict):
    """
    Plots the Recall@K and nDCG@K curves

    :param k_values: a list of the values of K
    :param recall_dict: recall object from evaluate_searches
    :param ndcg_dict: ndcg object from evaluate_searches
    :return:
    """
    recall_values = [recall_dict[k] for k in k_values]
    ndcg_values = [ndcg_dict[k] for k in k_values]

    plt.figure(figsize=(8, 5))

    # Plot lines
    plt.plot(k_values, recall_values, marker='o', color='blue', label='Recall@K')
    plt.plot(k_values, ndcg_values, marker='o', color='orange', label='nDCG@K')

    # Titles and labels
    plt.title("Retrieval Metrics Across K")
    plt.xlabel("K")
    plt.ylabel("Score")

    # Increase y-axis max so points don't touch the top
    plt.ylim(0, 1.05)

    # Remove top and right borders (spines)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend
    plt.legend()

    plt.tight_layout()
    plt.show()


def build_results_table(k_values, recall_dict, mrr, ndcg_dict):
    """
    Creates a table with the results of the retriever.

    :param k_values: a list of the values of K to assess
    :param recall_dict: recall object from the output of evaluate_searches
    :param mrr: the MRR score
    :param ndcg_dict: ndcg object from the output of evaluate_searches
    :return: a Pandas dataframe
    """

    data = {'Metric': ['Recall', 'nDCG', 'MRR']}

    for k in k_values:
        data[f'@{k}'] = [
            recall_dict[k],  # Row for Recall
            ndcg_dict[k],    # Row for nDCG
            None             # Row for  MRR
        ]

    data['MRR'] = [None, None, mrr]

    df = pd.DataFrame(data)

    return df


# ----------------
# Main function
# ----------------

def main():
    k_values = [1,2,4,7,10]
    recall, mrr, ndcg = evaluate_searches(INCIDENT_DIR, k_values)

    plot_recall_and_ndcg(k_values, recall, ndcg)

    table = build_results_table(k_values, recall, mrr, ndcg)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()