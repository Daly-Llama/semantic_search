# Semantic KCS Knowledge Search

A semantic information retrieval model that surfaces the most relevant knowledge articles for a given support incident, optimized for organizations that follow the **Knowledge Centered Service (KCS)** methodology.

---

## Overview

Support workers often struggle to find relevant knowledge when troubleshooting customer issues — especially in large or inconsistently documented knowledge bases. This project addresses that problem by building a semantic search engine that compares the text of a support incident against a corpus of KCS knowledge articles and returns the top *K* most similar articles ranked by cosine similarity.

What makes this model distinctive is its alignment with KCS article structure. KCS articles contain dedicated **Issue** and **Environment** fields written in customer-facing language — exactly the kind of language that appears in support tickets. By embedding only those fields (rather than the full article), the model is optimized for the findability patterns that KCS is designed to produce.

The project also includes an **explanation layer** that surfaces shared keywords, named entities, noun chunks, and the strongest sentence-level matches between the incident and each recommended article — giving analysts visibility into *why* a result was recommended.

---

## Directory Structure

```
semantic_search/
├── data/
│   └── incidents/                 # Synthetic incident JSON files (3,796 incidents)
│   # NOTE: data/articles/ and data/article_embeddings.jsonl are excluded
│   # from this repository. See "Preparing Your Data" below.
└── src/
    ├── article_embedder.py        # Converts KCS articles to embeddings
    ├── semantic_search.py         # Core search logic
    ├── search_evaluation.py       # Batch evaluation (Recall, MRR, nDCG)
    └── result_explanation.py      # Human-readable explanation layer
```

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- A virtual environment (recommended)

### Install dependencies

```bash
pip install sentence-transformers scikit-learn spacy numpy pandas matplotlib
python -m spacy download en_core_web_sm
```

---

## Preparing Your Data

This repository does not include knowledge article data. You have two options:

**Option 1 — Use your own KCS knowledge base**

Place your knowledge article JSON files in `data/articles/`. Each file should follow the KCS article structure with `metadata` and `body` fields. If your articles use different field names, update the extraction logic in `article_embedder.py` to match your schema before proceeding.

**Option 2 — Scrape the USD knowledge base (for testing/reference purposes)**

The scraper used to build the original dataset is part of the companion [Link Validator](https://github.com/Daly-Llama/link_validator/tree/master) project. Refer to that repository for instructions. Note that the University of South Dakota knowledge base content is their intellectual property and should not be republished.

### Generate article embeddings

Once your articles are in `data/articles/`, generate their embeddings:

```bash
python src/article_embedder.py
```

This encodes the title, Issue/Question, and Environment fields of each article using `all-MiniLM-L6-v2` and writes the results to `data/article_embeddings.jsonl`. This file must exist before running searches or evaluations.

---

## Usage

### Live search (interactive)

Run a search interactively from the command line:

```bash
python src/semantic_search.py
```

You will be prompted to enter a short description and a detailed description of the incident. The model returns the top 5 most similar articles along with a human-readable explanation of why each was recommended.

### Programmatic search

```python
from semantic_search import live_search
from result_explanation import live_explanation, load_sentence_transformer

incident_text = "User cannot log in to VPN. Receives error 'Authentication failed' on Windows 11."

results = live_search(incident_text, top_k=5)

transformer = load_sentence_transformer()
explanation = live_explanation(incident_text, results, transformer)

print(explanation)
```

**Example output:**

```
KB0012345 - Similarity: 91.34%

Shared lemmas: vpn, authentication, error, windows, fail, log
Shared entities: windows 11
Shared noun chunks: authentication failed, vpn connection

Strongest Sentence Matches:
Sentence Match #1
  Incident: User cannot log in to VPN.
  Article:  Users may be unable to connect to the VPN client.
  Similarity: 93.21%
------------------------------------------------------------
```

---

## Evaluation

Run the full batch evaluation against all incidents in `data/incidents/`:

```bash
python src/search_evaluation.py
```

This computes **Recall@K**, **nDCG@K**, and **Mean Reciprocal Rank (MRR)** across multiple values of K, prints a results table, and displays a line chart.

### Results (synthetic data)

| Metric | @1     | @2     | @4     | @7     | @10    | MRR    |
|--------|--------|--------|--------|--------|--------|--------|
| Recall | 0.9004 | 0.9621 | 0.9839 | 0.9947 | 0.9976 | —      |
| nDCG   | 0.9004 | 0.9393 | 0.9497 | 0.9536 | 0.9545 | —      |
| MRR    | —      | —      | —      | —      | —      | 0.9401 |

An MRR of **0.94** indicates the correct article is ranked first in the vast majority of searches. Recall reaches **99.8%** by K=10.

> These scores reflect performance on synthetic incident data reverse-engineered from the same knowledge articles. Real-world performance is expected to be lower. See [Limitations](#limitations--future-work) below.

---

## Limitations & Future Work

**Synthetic data ceiling.** The incidents were synthetically generated from the same knowledge articles used for search, meaning they share vocabulary and structure more than real incidents would. This inflates all reported metrics. Organizations deploying this model should evaluate it against their own labeled incident data.

**Semantic similarity is not a guarantee.** High cosine similarity does not always mean the correct article. Analysts should treat results as suggestions, not answers, and maintain manual searching skills as a fallback.

**No feedback loop (yet).** The model cannot learn from analyst corrections. The recommended interim workflow is for analysts to improve article text directly when they find a better match — consistent with KCS guidelines. Future iterations could incorporate incident-to-article link data as a formal learning signal.

**Knowledge base growth.** Performance may degrade as semantically similar articles accumulate. Running `search_evaluation.py` periodically is recommended to monitor for drift.

**Real-time embedding updates.** New or updated articles should have embeddings regenerated and written to `article_embeddings.jsonl` immediately upon change, rather than relying on periodic full rebuilds.

---

## Model

Embeddings are generated using [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) from the `sentence-transformers` library — chosen for its speed, small footprint (runs locally without internet access), and strong performance on semantic similarity tasks.

---

## Author

**Dallin Nielson**  
M.S. Data Science — Bellevue University  
[LinkedIn](#) · [GitHub](#)