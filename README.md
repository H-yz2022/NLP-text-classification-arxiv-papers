# NLP Text Classification — arXiv Papers

Which AI field is this paper? Given the title and abstract of a research paper, predict its arXiv category among
seven AI-related fields. A complete NLP workflow on 13,985 real papers: collect and clean the data, explore it,
compare ten models from word counts to fine-tuned transformers, test the winner once, and decide how it should be used.

**Live report:** https://dl-visual-classification.vercel.app/nlp-arxiv.html *(published together with the vision project from
[DL-visual-classification-cat-vs-dog](https://github.com/H-yz2022/DL-visual-classification-cat-vs-dog), folder `docs/`)*
**Notebook:** [`NLP_ArxivPaperClassification.ipynb`](NLP_ArxivPaperClassification.ipynb): all cells executed on a Colab T4 GPU, with written observations
**Run it yourself:** [Open in Colab](https://colab.research.google.com/github/H-yz2022/NLP-text-classification-arxiv-papers/blob/main/NLP_ArxivPaperClassification.ipynb)

## Results

| | |
|---|---|
| **Test macro-F1** | **0.777** (95 % bootstrap CI 0.759 – 0.793) on 2,098 unseen papers |
| Test accuracy / top-2 accuracy | 78.0 % / 91.2 % |
| Errors that name a field the authors also listed | 33 % (counting those as right: 85.3 % accuracy) |
| Best classical model | TF-IDF + logistic regression, validation macro-F1 0.739 in 22 s |
| Final model | fine-tuned SciBERT averaged with TF-IDF + logistic regression |
| Decision policy | suggest the top two fields; automate only when confidence ≥ 0.87 (36 % of test papers, 95.5 % accurate; threshold read off the test curve, so slightly optimistic) |

| Field | cs.RO | cs.IR | cs.CV | stat.ML | cs.CL | cs.LG | cs.AI |
|---|---|---|---|---|---|---|---|
| Test F1 | 0.93 | 0.88 | 0.86 | 0.86 | 0.71 | 0.62 | 0.59 |

## Model selection (validation set)

| Model | Family | Macro-F1 | Accuracy | Training | Parameters |
|---|---|---|---|---|---|
| **Ensemble: SciBERT + TF-IDF LR** | ensemble | **0.762** | 76.6 % | 7.8 min | 111.0 M |
| SciBERT (fine-tuned) | pretrained, fine-tuned | 0.756 | 76.1 % | 7.4 min | 109.9 M |
| TF-IDF + Logistic Regression | classical NLP | 0.739 | 74.1 % | 22 s | 1.1 M |
| TF-IDF + Linear SVM | classical NLP | 0.737 | 74.3 % | 0.57 s | 1.1 M |
| DistilBERT (fine-tuned) | pretrained, fine-tuned | 0.734 | 74.2 % | 3.8 min | 67.0 M |
| MiniLM embeddings + LR | pretrained, frozen | 0.724 | 72.6 % | 43 s | 22.7 M |
| TextCNN (from scratch) | neural, from scratch | 0.722 | 72.3 % | 56 s | 3.9 M |
| TF-IDF + Naive Bayes | classical NLP | 0.701 | 72.0 % | 0.03 s | 1.1 M |
| BiLSTM (from scratch) | neural, from scratch | 0.657 | 67.0 % | 28 s | 3.9 M |
| Majority class | baseline | 0.036 | 14.3 % | – | – |

Takeaways: word counts are a strong baseline (TF-IDF beats both networks trained from scratch); pretraining is what
makes neural models win, and pretraining on scientific text matters (SciBERT > DistilBERT); averaging SciBERT with
TF-IDF adds a little more. Every model levels off below 0.8 because many papers genuinely belong to two fields
(98 % of stat.ML papers are also listed in cs.LG).

![Model selection](results_nlp/figures/selection.png)
![Per-field F1 of every model and training curves](results_nlp/figures/selection_detail.png)

## Pipeline

| Step | What happens | Key finding |
|---|---|---|
| 1. Data | arXiv API: the 2,000 most recent papers per primary category (cs.AI, cs.CL, cs.CV, cs.IR, cs.LG, cs.RO, stat.ML) | 14,000 papers; busy fields cover 16 days, stat.ML 232 days |
| 2. Data quality | empty, duplicate, withdrawn, very short, non-English and LaTeX-heavy abstracts | 15 removed (12 withdrawn, 3 too short); LaTeX kept as signal |
| 3. EDA | class balance, abstract length, publication windows, cross-listing, χ² distinctive words | balanced; strong vocabulary per field; heavy overlap between cs.AI, cs.LG and stat.ML |
| 4. Split | stratified 70 / 15 / 15 | train 9,789 / validation 2,098 / test 2,098 |
| 5. Model selection | 10 models in 6 families, scored on validation macro-F1 | ensemble 0.762 > SciBERT 0.756 > TF-IDF LR 0.739 |
| 6. Tuning | 12-trial grid for TF-IDF + logistic regression (n-grams × C × min_df) | best 0.743; tuning does not change the ranking |
| 7. Evaluation | test set once: macro-F1 with bootstrap CI, confusion matrix, per-field F1, errors, t-SNE map, top terms | 0.777 macro-F1; errors concentrate in overlapping fields |
| 8. Decision policy | top-2 suggestions, confidence threshold for automation | 91.2 % top-2; 36 % automated at 95.5 % accuracy |

![Confusion matrix and F1 per field](results_nlp/figures/confusion_f1.png)
![t-SNE map of the test abstracts](results_nlp/figures/tsne.png)

## Repository layout

```
NLP_ArxivPaperClassification.ipynb   the full project, executed (Colab, T4 GPU)
data/
  arxiv_abstracts.csv                the 14,000 papers used (title, abstract, categories, date)
results_nlp/
  metrics.json                       every number in the report
  figures/                           all figures from the notebook
requirements.txt
```

## Run it

**Google Colab (recommended, about 35 minutes):**

1. Open the notebook in Colab ([link](https://colab.research.google.com/github/H-yz2022/NLP-text-classification-arxiv-papers/blob/main/NLP_ArxivPaperClassification.ipynb)).
2. *Runtime → Change runtime type → T4 GPU → Save*.
3. To reuse the same papers, drag `data/arxiv_abstracts.csv` into the Files panel (or choose it when the data cell asks).
   Without it, the notebook collects new papers from the arXiv API (about 20 minutes more, and different papers).
4. *Runtime → Run all*. The last cell downloads `results_nlp.zip`.

The notebook is built to run unattended: TensorFlow is capped at 2 GB of GPU memory so the PyTorch transformers get
the rest, a transformer that still runs out of memory retries with a smaller batch (same effective batch size),
model downloads retry, and finished models are saved in `cache_nlp/` so a second *Run all* after a crash continues
where it stopped. Without a GPU on Colab it stops at once with instructions.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook NLP_ArxivPaperClassification.ipynb
```

## Data and credits

- Thank you to arXiv for use of its open access interoperability. arXiv metadata (titles, abstracts, categories) is
  available under CC0; the full texts are not used.
- Devlin et al., *BERT*, NAACL 2019 · Sanh et al., *DistilBERT*, 2019 · Beltagy, Lo & Cohan, *SciBERT*, EMNLP 2019 ·
  `sentence-transformers/all-MiniLM-L6-v2` · all via Hugging Face.
