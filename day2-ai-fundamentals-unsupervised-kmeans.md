# AI Fundamentals Bootcamp — Day 2 Addendum: Unsupervised Learning (K-Means)

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 14, 2026

---

## Unsupervised Learning: K-Means

### Supervised vs. Unsupervised — A Key Structural Difference

Unsupervised learning is fundamentally not like the supervised models covered earlier.

Recall from the ML Fundamentals theory section: **Supervised learning** uses labeled data — every example comes with a known "correct answer" (e.g., Titanic's `survived` column). The model learns by comparing its predictions against those known answers, and gets scored using metrics like accuracy or R².

**Unsupervised learning has no labels at all.** There's no "correct answer" column to compare against — just raw data points. This changes what the model actually *does*:

> **Unsupervised learning is an algorithm that gets executed, that's it — to generate the resulting groupings/graph.**

- With supervised learning, there's a whole cycle: train → predict → compare to real answers → measure error.
- With unsupervised learning (like K-Means), the algorithm simply **runs once**, examines the data's natural structure, and **groups similar points together** — there's no "correct" grouping to check against, since nothing was labeled in the first place.

### What is a Cluster?

- A **cluster** is a group of data points that are **similar to each other**, based on their features — points within the same cluster are close together (by some measure of distance), while points in different clusters are further apart.
- **Beginner analogy:** imagine dumping a mixed bag of fruit onto a table with no labels at all — apples, oranges, grapes. Without being told what each fruit is called, natural grouping would happen based on what looks similar (size, color, shape) — apples together, oranges together, grapes together. That grouping, done purely by similarity rather than by a known label, is exactly what clustering does with data.

### How Predicting Works in an Unsupervised Model

> **When predicting in an unsupervised model, the result is simply which cluster a new point belongs to.**

This is a fundamentally different notion of "prediction" compared to supervised learning:

| | Supervised Prediction | Unsupervised (Clustering) Prediction |
|---|---|---|
| What's predicted | An actual value/category (e.g., price, survived) | Which existing cluster the new point belongs to |
| What it's compared against | A known real answer | Nothing — there's no "correct" cluster to check against |
| What "correct" means | Matches the real label | N/A — it's about consistency/similarity, not correctness |

**In plain terms:** a new data point isn't predicted to be "true" or "false," or a number — it's simply assigned to whichever existing group it's most similar to, based on the patterns the algorithm already found.

---

### Hands-On: K-Means with the Iris Dataset

```python
from sklearn.datasets import load_iris

iris_df = load_iris()
X = iris_df.data
X
```

- **The Iris dataset** is one of the most famous, classic datasets in all of machine learning — measurements of 150 flowers across 3 species, with 4 features per flower: sepal length, sepal width, petal length, petal width. (Reference: [Iris flower data set — Wikipedia](https://en.wikipedia.org/wiki/Iris_flower_data_set))
- `load_iris()` — scikit-learn ships this dataset built-in (similar to how Seaborn shipped the Titanic dataset), no download needed.
- `X = iris_df.data` — grabs just the **feature measurements** (the 4 numeric columns) — notice there's **no `y`** this time. Unlike every supervised example seen previously, there's no target/label being extracted, because unsupervised learning doesn't use one.

> **Worth knowing:** the Iris dataset technically *does* include species labels internally (setosa, versicolor, virginica) — but they're deliberately **not used** here, specifically to demonstrate how clustering discovers groupings **without** access to those labels. This is actually a great way to sanity-check how well K-Means performs, since the true species groupings can be compared informally against what the algorithm found on its own, after the fact.

```python
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

kmeans = KMeans(n_clusters=3, random_state=42)
```

**What is K-Means? What's its role?**

- **K-Means** is the simplest and most widely used clustering algorithm — its role is to **automatically group data points into a specified number of clusters**, based purely on how close together the points are.
- `n_clusters=3` — this is the key parameter: it tells the algorithm **how many groups to find**. Here, 3 was chosen (a reasonable/informed guess, since the Iris dataset is known to have 3 species — though the algorithm itself has no knowledge of that).
- **A simplified version of how K-Means actually works, step by step:**
  1. Randomly place `k` (here, 3) "center points" among the data.
  2. Assign every data point to whichever center is closest to it.
  3. Recalculate each center's position as the *average* of all points now assigned to it.
  4. Repeat steps 2–3 until the centers stop moving significantly (the clusters stabilize).
- **Beginner analogy:** imagine 3 people standing in a crowded room, each trying to gather the closest group of people around themselves. Everyone walks to whichever person is nearest. Then each of the 3 people moves to stand in the *middle* of their new group. People re-check who's now closest and might switch groups. This repeats until everyone settles into a stable group — that's essentially K-Means.

```python
clusters = kmeans.fit_predict(X)
clusters
```

- `.fit_predict(X)` — combines two steps in one call: **fit** (run the K-Means algorithm to find the clusters) and **predict** (assign every point in `X` to one of those clusters).
- The result, `clusters`, is a list of numbers (like `0`, `1`, `2`) — one per flower — indicating **which cluster group** that flower was placed into. These numbers are just labels for the groups themselves (cluster "0," "1," "2") — they don't correspond to any real species name; K-Means has no idea what a "setosa" is, it just found 3 natural groupings in the numbers.

```python
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=clusters)
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.title('K-Means Clustering')
plt.show()
```

- `X[:, 0]` and `X[:, 1]` — NumPy-style indexing selecting the **first two columns** of the feature array — here, Sepal Length and Sepal Width specifically (out of the 4 available features), so the result can be plotted on a normal 2D chart.
- `c=clusters` — colors each point according to which cluster it was assigned to — this is what visually reveals the groupings.

**Reading the actual result:** the scatter plot shows three visually distinct colored groups — a **teal/green cluster** (smaller sepal length, generally wider sepal width — the upper-left region), a **yellow cluster** (mid-range sepal length, more compact/lower sepal width), and a **purple cluster** (the largest sepal lengths, spread across the right side of the plot). While there's some visible overlap between the yellow and purple clusters (expected, since only 2 of the 4 available features are being plotted here — the full separation uses all 4 dimensions, which can't be drawn on a flat 2D chart), the clustering clearly found real, meaningful structure in the data — closely mirroring how the 3 actual Iris species tend to separate by these measurements.

### How to Test an Unsupervised Model

> **To test an unsupervised model: add new data and see where the new point lands in the plot figure.**

- Since there's no "correct answer" to check predictions against (no accuracy/R² score makes sense here in the same way), a practical, intuitive way to sanity-check a clustering model is: **feed it a brand-new data point, and visually confirm it lands in a sensible cluster** — e.g., if a new flower with a very short sepal length is added, does it land in the cluster that already contains other short-sepal flowers? If yes, that's a good, common-sense confirmation the clustering is behaving sensibly.

### Tuning — Parameters Still Matter Here Too

> **How to tune? Every ML model is all about parameters — changing them and observing whether results get better or worse.**

- This directly echoes the tuning principle from the Decision Tree's `max_depth` parameter covered earlier — **unsupervised models are tuned too**, just with different parameters relevant to clustering.
- The most important parameter for K-Means is exactly the one set above: **`n_clusters`** — choosing too few clusters can lump genuinely different groups together; choosing too many can artificially split a single real group into multiple pieces.
- The official documentation ([scikit-learn's KMeans page](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)) lists other tunable parameters as well (e.g., how the initial center points are chosen, how many times the algorithm retries with different starting points) — reinforcing a theme throughout this report: **getting good results is rarely just "run the default settings," it's an iterative process of adjusting parameters and observing the impact.**

### When Is Unsupervised Learning Needed?

Bringing this back to the earlier decision framework ("How to Pick the Right ML Approach"): **unsupervised learning is the right choice specifically when there's no labeled data available** — i.e., no known "correct answer" column exists in the dataset.

**Common real-world scenarios where this applies:**

- **Customer segmentation** — grouping customers by purchasing behavior, without predefined categories, to discover natural customer types.
- **Anomaly/fraud detection** — identifying unusual data points that don't fit into any normal cluster.
- **Organizing large amounts of unlabeled data** — e.g., automatically grouping news articles by topic, without anyone manually tagging each one first.
- **Exploratory data analysis** — simply trying to understand a new dataset's natural structure before deciding on a more specific modeling approach.

### Other Unsupervised Learning Algorithms

K-Means was covered because it's the simplest algorithm of unsupervised learning — but it's far from the only one. Revisiting the earlier breakdown of unsupervised learning sub-types, here are some of the more common algorithms beyond K-Means:

| Algorithm | Category | Brief Description |
|---|---|---|
| **K-Means** | Clustering | Groups points into `k` clusters based on distance to cluster centers (covered here) |
| **Hierarchical Clustering** | Clustering | Builds a tree-like structure of nested clusters, without needing to pre-specify the number of clusters upfront |
| **DBSCAN** | Clustering | Groups points based on density (how tightly packed they are), and can automatically detect outliers/noise points that don't belong to any cluster |
| **PCA (Principal Component Analysis)** | Dimension Reduction | Reduces the number of features/variables while preserving as much important information as possible |
| **Apriori / Association Rules** | Associate Rule Learning | Discovers relationships between items (the "customers who buy bread also buy butter" example) |

> **Bootcamp scope note:** K-Means was covered as the entry point specifically because it's the most intuitive and widely used starting algorithm for clustering — the others above are good to be aware of conceptually, but weren't hands-on coded in this particular session.

### What is a "Model," Really? (A Full-Circle Definition)

A foundational question worth answering clearly, now that both supervised and unsupervised examples have been seen in full: **what is a model?**

- A **model**, in Machine Learning, is the **output of the training process** — a mathematical structure (with either learned parameters, like a trained Decision Tree's branching rules, or discovered structure, like K-Means' cluster centers) that can be used to make predictions or groupings on new data.
- **It's important to see that "model" means slightly different things depending on context, but the core idea is consistent:**

| Context | What "the model" actually is |
|---|---|
| Linear Regression | The learned coefficients/weights that combine input features into a predicted number |
| Decision Tree | The specific tree of yes/no questions learned from the training data |
| Random Forest / XGBoost | The collection of many individual trees, combined |
| K-Means (this section) | The final positions of the cluster centers, discovered from the data |
| An LLM | The billions of trained parameters inside the neural network, learned from massive text data |

**The unifying definition:** regardless of the specific technique, a **model is the "learned result"** — whatever a training process (learning from examples, not hard-coded rules) actually produces, ready to be reused, again and again, on brand-new data it hasn't seen before, without needing to repeat the training process each time (this connects directly to the earlier discussion on exporting a model with `pickle`/`joblib` — because a trained model, once produced, is a genuinely reusable artifact).

---

**Summary — what this addendum covers:**

| Concept | Purpose |
|---|---|
| Supervised vs. Unsupervised (structural difference) | No labels, no "correct answer" cycle — just pattern discovery |
| Cluster | A group of similar data points, found automatically |
| K-Means | The simplest clustering algorithm — groups data into `k` clusters by distance to centers |
| `n_clusters` | The key tunable parameter — how many groups to find |
| Testing an unsupervised model | Visually confirming new points land in sensible clusters |
| When unsupervised learning is needed | No labeled data available — segmentation, anomaly detection, exploration |
| Other clustering/unsupervised algorithms | Hierarchical Clustering, DBSCAN, PCA, Association Rules |
| "What is a model?" | The reusable, learned output of any training process — regardless of ML type |

This closes out Day 2's Machine Learning coverage with the other major branch of ML (unsupervised learning), completing the full picture alongside supervised learning before Day 3's CRISP-DM project work and LLM material.
