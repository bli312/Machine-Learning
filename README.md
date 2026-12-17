# UCSC CSE 142 — Machine Learning

**Course:** CSE 142 — Machine Learning (University of California, Santa Cruz)  
**Author:** Leo Li (`bli312`)

Coursework, from-scratch machine learning implementations, written reports, and the final neural language modeling project for UCSC CSE 142. The core machine learning implementations are in **HW2–HW4** (linear classification, Naïve Bayes & decision trees, K-Means & GMM clustering) and the **Final Project** (Word2Vec + MLP neural language model), while **HW1** and **HW5** focus on probability/statistics math, exploratory data analysis, and backpropagation derivations.

---

## Assignments & Projects Overview

| Project | Focus | Models / Techniques | Datasets | Notebook(s) & Report |
| :--- | :--- | :--- | :--- | :--- |
| **HW1** | Math & EDA | Conditional probability, expectation/variance, Pandas & Seaborn (`relplot`, `regplot`) | NYT COVID-19 (`covid_19.csv`) | [`Assignment1.ipynb`](hw1-math-probability-and-covid-eda/Assignment1.ipynb) |
| **HW2** | **ML Implementation** | Custom **Perceptron**, `LinearSVC`, `LogisticRegression`, feature engineering | UCI Spambase, Universal Declaration of Human Rights (EN/NL) | [`spam_filter.ipynb`](hw2-linear-classification-perceptron-svm-logreg/spambase/spam_filter.ipynb), [`language_id.ipynb`](hw2-linear-classification-perceptron-svm-logreg/universal-declaration/language_id.ipynb), [Report](hw2-linear-classification-perceptron-svm-logreg/CSE%20142%20HW%202%20Report.pdf) |
| **HW3** | **ML Implementation** | Custom **Naïve Bayes** (with smoothing) & **Decision Tree** (information gain) vs. `CategoricalNB`, `DecisionTreeClassifier` | UCI Mushroom, Congressional Voting Records | [`mushroom.ipynb`](hw3-naive-bayes-and-decision-trees/mushroom/mushroom.ipynb), [`voting.ipynb`](hw3-naive-bayes-and-decision-trees/congressional%2Bvoting%2Brecords/voting.ipynb), [Report](hw3-naive-bayes-and-decision-trees/CSE%20142%20HW3%20Report.pdf) |
| **HW4** | **ML Implementation** | Custom **K-Means** & **Gaussian Mixture Model (EM)** vs. scikit-learn `KMeans`, `GaussianMixture` | Animal weight/length measurements (`hw4_dataset.csv`) | [`Expectation_Maximization.ipynb`](hw4-unsupervised-clustering-kmeans-gmm-em/Expectation_Maximization.ipynb), [Report](hw4-unsupervised-clustering-kmeans-gmm-em/CSE%20142%20HW4%20Report.pdf) |
| **HW5** | Math & NN Basics | 5-neuron NN forward pass & backpropagation ($\delta_i$) math, manual trace, SGD training | Synthetic 1D regression samples | [`Homework5.ipynb`](hw5-neural-network-backprop-math-and-sgd/Homework5.ipynb) |
| **Final Project** | **Neural Language Model** | Word2Vec embeddings (`word2vec`) + `MLPClassifier` (ReLU, Logistic, Tanh, Identity), surprisal & sampling | Brown / Gutenberg / Reuters corpora | [`final_language_model.ipynb`](final-project-neural-language-model/final_language_model.ipynb) |

---

## Repository Layout

```text
Machine-Learning/
├── README.md
├── .gitignore
├── hw1-math-probability-and-covid-eda/
│   ├── Assignment1.ipynb
│   ├── covid_19.csv
│   ├── covid_19_test.csv
│   └── *.png
├── hw2-linear-classification-perceptron-svm-logreg/
│   ├── README.md
│   ├── hw2.pdf
│   ├── CSE 142 HW 2 Report.pdf
│   ├── spambase/
│   │   ├── spam_filter.ipynb
│   │   └── spambase*.data / .names / .DOCUMENTATION
│   └── universal-declaration/
│       ├── language_id.ipynb
│       ├── language_new.ipynb
│       └── english.txt / dutch.txt / language_dev.txt / language_test.txt
├── hw3-naive-bayes-and-decision-trees/
│   ├── README.md
│   ├── hw3.pdf
│   ├── CSE 142 HW3 Report.pdf
│   ├── mushroom/
│   │   ├── mushroom.ipynb
│   │   └── agaricus-lepiota.data / .names
│   └── congressional+voting+records/
│       ├── voting.ipynb
│       └── house-votes-84.data / .names
├── hw4-unsupervised-clustering-kmeans-gmm-em/
│   ├── README.md
│   ├── hw4.pdf
│   ├── CSE 142 HW4 Report.pdf
│   ├── Expectation_Maximization.ipynb
│   ├── hw4_dataset.csv
│   └── *.png
├── hw5-neural-network-backprop-math-and-sgd/
│   ├── Homework5.ipynb
│   └── *.png
└── final-project-neural-language-model/
    ├── final_language_model.ipynb
    ├── embedding_explore.py
    ├── generate_training.py
    ├── bigger_corpus.py
    ├── run_word2vec.sh / train_embeddings.sh
    └── vec.txt / bigger.txt / sentences_* / *.csv / *.png
```

---

## Environment Setup

**Python:** 3.10+ recommended (developed with Python 3.12)

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter pillow tqdm
```

If regenerating the corpus scripts in `final-project-neural-language-model/` (`generate_training.py`, `bigger_corpus.py`):

```bash
pip install nltk
```

---

## Project Details & How to Run

> **Note:** Run cells sequentially from top to bottom inside each notebook's working directory so relative dataset and image paths resolve correctly.

### HW1 — Math, Probability & COVID-19 EDA
- **Directory:** [`hw1-math-probability-and-covid-eda/`](hw1-math-probability-and-covid-eda/)
- **Tasks:** Bayes/conditional probability and expectation/variance proofs, followed by Pandas filtering/aggregation and Seaborn visualization (`relplot`, `regplot`) on `covid_19.csv`.
- **Run:** Open [`Assignment1.ipynb`](hw1-math-probability-and-covid-eda/Assignment1.ipynb) and run all cells in order.

### HW2 — Linear Classification Models (Perceptron, LinearSVC, Logistic Regression)
- **Directory:** [`hw2-linear-classification-perceptron-svm-logreg/`](hw2-linear-classification-perceptron-svm-logreg/)
- **Assignment & Report:** [`hw2.pdf`](hw2-linear-classification-perceptron-svm-logreg/hw2.pdf) · [`CSE 142 HW 2 Report.pdf`](hw2-linear-classification-perceptron-svm-logreg/CSE%20142%20HW%202%20Report.pdf) · [`README.md`](hw2-linear-classification-perceptron-svm-logreg/README.md)
- **Notebooks:**
  1. **Spam Filtering:** [`spambase/spam_filter.ipynb`](hw2-linear-classification-perceptron-svm-logreg/spambase/spam_filter.ipynb) — Binary classification on `spambase_shuffled.data` comparing custom Perceptron (`perceptron_train`, `new_perceptron_train`), `LinearSVC` (tuning `C` with/without `StandardScaler`), and `LogisticRegression`.
  2. **Language Identification (EN vs. NL):** [`universal-declaration/language_id.ipynb`](hw2-linear-classification-perceptron-svm-logreg/universal-declaration/language_id.ipynb) — Feature engineering over 26 letter counts + 9 digraphs (`th`, `ij`, `ie`, `ei`, `aa`, `ee`, `ii`, `oo`, `uu`) using Universal Declaration of Human Rights text (`english.txt`, `dutch.txt`) and collected dev/test sentences (`language_dev.txt`, `language_test.txt`).

### HW3 — Naïve Bayes & Decision Trees
- **Directory:** [`hw3-naive-bayes-and-decision-trees/`](hw3-naive-bayes-and-decision-trees/)
- **Assignment & Report:** [`hw3.pdf`](hw3-naive-bayes-and-decision-trees/hw3.pdf) · [`CSE 142 HW3 Report.pdf`](hw3-naive-bayes-and-decision-trees/CSE%20142%20HW3%20Report.pdf) · [`README.md`](hw3-naive-bayes-and-decision-trees/README.md)
- **Notebooks:**
  1. **Mushroom Classification (Edible vs. Poisonous):** [`mushroom/mushroom.ipynb`](hw3-naive-bayes-and-decision-trees/mushroom/mushroom.ipynb) — From-scratch categorical Naïve Bayes (comparing unsmoothed vs. Laplace-smoothed likelihoods) and ID3-style Decision Tree (`Node`, `DicisionTree` using entropy & information gain) compared against `CategoricalNB` and `DecisionTreeClassifier`.
  2. **Congressional Voting Records (Democrat vs. Republican):** [`congressional+voting+records/voting.ipynb`](hw3-naive-bayes-and-decision-trees/congressional%2Bvoting%2Brecords/voting.ipynb) — Same from-scratch NB and Decision Tree implementations evaluated across `thresh_size` stopping criteria and compared with scikit-learn.

### HW4 — Unsupervised Learning: K-Means & GMM (Expectation-Maximization)
- **Directory:** [`hw4-unsupervised-clustering-kmeans-gmm-em/`](hw4-unsupervised-clustering-kmeans-gmm-em/)
- **Assignment & Report:** [`hw4.pdf`](hw4-unsupervised-clustering-kmeans-gmm-em/hw4.pdf) · [`CSE 142 HW4 Report.pdf`](hw4-unsupervised-clustering-kmeans-gmm-em/CSE%20142%20HW4%20Report.pdf) · [`README.md`](hw4-unsupervised-clustering-kmeans-gmm-em/README.md)
- **Notebook:** [`Expectation_Maximization.ipynb`](hw4-unsupervised-clustering-kmeans-gmm-em/Expectation_Maximization.ipynb) — From-scratch `K_means` and multivariate `GMM` (EM algorithm) clustering on `hw4_dataset.csv` (animal weight vs. length), evaluating cluster counts ($k = 3, 5$, etc.) and comparing with `sklearn.cluster.KMeans` and `sklearn.mixture.GaussianMixture`.

### HW5 — Neural Networks & Backpropagation Math + SGD
- **Directory:** [`hw5-neural-network-backprop-math-and-sgd/`](hw5-neural-network-backprop-math-and-sgd/)
- **Notebook:** [`Homework5.ipynb`](hw5-neural-network-backprop-math-and-sgd/Homework5.ipynb) — Mathematical derivation of forward propagation and sigmoid backpropagation ($\delta_i$) with squared error loss, hand-computed forward/backward trace on a 5-neuron network, and stochastic gradient descent (SGD) training on 11 sample points.

### Final Project — Neural Language Model (Word2Vec + MLP)
- **Directory:** [`final-project-neural-language-model/`](final-project-neural-language-model/)
- **Notebook & Scripts:** [`final_language_model.ipynb`](final-project-neural-language-model/final_language_model.ipynb), [`embedding_explore.py`](final-project-neural-language-model/embedding_explore.py), [`train_embeddings.sh`](final-project-neural-language-model/train_embeddings.sh)
- **Tasks:**
  1. Trains 100-dimensional Word2Vec embeddings (`vec.txt`) and compares `MLPClassifier` architectures across 4 activation functions (`relu`, `logistic`, `tanh`, `identity`) and 6 hidden layer configurations over 50 epochs (best test loss & accuracy achieved with `relu` and hidden layers `(100, 50, 50, 50)`).
  2. Computes sequence surprisal (`negative_log_probability_for_sequence`, in bits) to verify the trained model assigns lower surprisal to natural test sentences than shuffled ones.
  3. Autoregressively samples sentences starting from `<START>, <START>` until `</s>`.

---

## References

- [UCI Machine Learning Repository — Spambase](https://archive.ics.uci.edu/dataset/94/spambase)
- [UCI Machine Learning Repository — Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom)
- [UCI Machine Learning Repository — Congressional Voting Records](https://archive.ics.uci.edu/dataset/105/congressional+voting+records)
- [Universal Declaration of Human Rights (UNRIC)](https://unric.org/en/human-rights-75/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
