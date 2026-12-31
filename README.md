# Topic Modeling: Coherence-Optimised LDA versus NMF

A comparison of two topic-modelling approaches on the same corpus — LDA (probabilistic, bag-of-words) and NMF (matrix factorisation, TF-IDF) — with the number of topics chosen by coherence rather than fixed by hand, and with the preprocessing pipeline itself treated as an experimental variable.

Status: academic project (text mining), fully executed with figures.

## Dataset

**AG News** — 8,000 news articles loaded from Hugging Face (`ag_news`, `train[:8000]`).

## What makes this more than a standard LDA notebook

Most topic-modelling write-ups pick a preprocessing recipe, pick *k*, and report the topics. Two decisions are made silently, and both change the answer. This project makes each one explicit.

### 1. Preprocessing sensitivity analysis

Five preprocessing variants were defined and run end to end:

`baseline` · `keep_question_marks` · `expand_abbrev` · `no_conjunctions` · `full_cleaning`

Each was scored on **vocabulary retention** (how much information survives) and **TF-IDF entropy** (how diverse what survives is), with KMeans + silhouette as a downstream clustering check. A convergence analysis then measured which words appear across variants and which are artefacts of one particular recipe.

**Result:** `keep_question_marks` was selected as the best quality/quantity compromise, and **53 words proved stable across 3+ variants** — those are the terms a reader can trust as genuinely present in the corpus rather than produced by a cleaning choice.

![Preprocessing sensitivity](figures/01_sensibilite_pretraitement_vue_ensemble.png)

### 2. Choosing *k* by coherence

Rather than assuming a topic count, C_v coherence was computed across k ∈ {2, 4, 6, 8, 10, 12} and the maximum taken.

**Result: k = 6**, coherence 0.5327 at the selected point.

![Coherence sweep](figures/08_lda_coherence_optimum.png)

## Results

Both models were then fitted with k = 6 on the same preprocessed corpus.

### Topic distribution

| | LDA | NMF |
| --- | --- | --- |
| Normalised entropy | **0.991** | 0.767 |
| Gini coefficient | **0.101** | 0.483 |
| Largest topic | 20.9% | 53.1% |
| Smallest topic | 12.7% | 4.3% |

LDA spreads documents evenly across all six topics (every topic between 12.7% and 20.9%). NMF concentrates: one topic absorbs over half the corpus while the smallest holds 4.3%.

![LDA distribution](figures/10_lda_distribution_topics.png)
![NMF distribution](figures/12_nmf_distribution_topics.png)

### Topic quality

NMF's topics are the sharper ones despite the imbalance — they read as clean, nameable events:

| Topic | Leading terms |
| --- | --- |
| 1 | said, quot, new, microsoft, plan |
| 2 | gold, athens, medal, olympic, phelps |
| 3 | najaf, iraq, sadr, shrine, cleric |
| 4 | oil, price, stock, crude, barrel |
| 5 | google, ipo, share, offering, search |
| 6 | profit, reuters, target, stocks, quickinfo |

That is the trade-off the comparison surfaces: **LDA gives a balanced partition, NMF gives sharper themes.** Agreement between the two assignments is only **27.7%**, so they are not interchangeable — they are complementary views of the same corpus.

![NMF topic terms](figures/11_nmf_topics_mots_cles.png)
![Topic-word heatmap](figures/topic_word_heatmap.png)

BERTopic was additionally run where the environment supported it; its topic table is included as `bertopic_topic_info.csv`.

## Interactive output

`lda_visualisation_interactive.html` is a pyLDAvis view of the fitted LDA model — open it in a browser to explore inter-topic distances and per-topic term relevance.

## Installation and use

```bash
pip install -r requirements.txt
jupyter notebook topic_modeling_lda_vs_nmf.ipynb
```

The dataset downloads automatically on first run via the `datasets` library; no manual download step. Run the notebook top to bottom. NLTK resources are fetched in the setup cell.

## Repository structure

```
topic_modeling_lda_vs_nmf.ipynb      Full pipeline, executed with outputs
figures/                             14 generated figures
lda_visualisation_interactive.html   pyLDAvis interactive view
bertopic_topic_info.csv              BERTopic topic table
```

The notebook is written in French; figures, metrics and topic terms are readable in either language.

## Technologies

Python · scikit-learn · gensim · NLTK · BERTopic · pyLDAvis · pandas · NumPy · Matplotlib · Seaborn · Plotly · WordCloud

## Skills demonstrated

- Treating preprocessing as an experimental variable rather than a fixed prelude, and quantifying which findings survive it
- Model selection by coherence sweep instead of an assumed topic count
- Comparing a probabilistic model against a matrix factorisation on equal footing, and reporting where they disagree
- Distributional evaluation of clustering quality (entropy, Gini, inter-model agreement) beyond eyeballing top words
- Communicating unsupervised results through targeted visualisation

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
