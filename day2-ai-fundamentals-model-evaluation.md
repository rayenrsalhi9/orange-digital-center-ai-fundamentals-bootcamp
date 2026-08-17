# AI Fundamentals Bootcamp — Day 2: Model Evaluation & Generalization

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 14, 2026

---

## 11. Model Evaluation & Generalization

### From One Big Fit to Train/Test Split

**Version 1 (earlier code — no evaluation):**
```python
model.fit(X, y)
```
- The model was trained on **all** the data, with nothing held back to check if it actually learned anything useful — there'd be no way to know if it just "memorized" the data or genuinely learned the pattern.

**Version 2 (updated code — manual split first):**
```python
X_train, X_test = X[:8000], X[8000:]
y_train, y_test = y[:8000], y[8000:]
```
- Splits the 10,000 rows: first 8,000 rows → training, last 2,000 rows → testing.
- **Why split at all?** Evaluation requires data the model has **never seen** to fairly check if it actually learned a general pattern, rather than just memorized the training examples.

**Version 3 (final code — proper split with `train_test_split`):**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- `train_test_split` from scikit-learn replaces the manual slicing — and does something the manual version **didn't**: it **shuffles the data randomly** before splitting.
- `test_size=0.2` → 20% of data becomes the test set, 80% becomes training (an 80/20 split — a very common default).
- `random_state=42` → a "seed" that makes the random shuffle **reproducible** — running the code again gives the exact same split, useful for consistent results when testing/debugging.

**Why shuffling matters:** *"choosing 80% for training and 20% for testing can be sometimes good in data and some other times not, we need to shuffle data."*

- If the dataset has any hidden order (e.g., sorted by date, or by category, or by price), a manual slice like `X[:8000]` might accidentally put **only certain kinds of data** in training and **different kinds** in testing.
- **Example:** if rows are sorted by `size` (all "small" rows first, then "medium", then "large"), slicing `[:8000]` might train the model almost entirely on "small" and "medium" products, then test it almost entirely on "large" — the model would perform poorly on the test set, not because it's a bad model, but because it never saw enough of that category during training.
- **Shuffling first** ensures the train and test sets both get a **representative, random mix** of the whole dataset — a fairer test.

---

### Evaluation Metrics — MAE, MSE, R²

After training, a way is needed to **measure how good the predictions actually are**. These three metrics answer that, each in a different way.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_predicted)
mse = mean_squared_error(y_test, y_predicted)
r2 = r2_score(y_test, y_predicted)
```

#### Mean Absolute Error (MAE)

- **What it measures:** the **average size of the mistake**, ignoring whether the model guessed too high or too low.
- **In plain terms:** "on average, how far off are the predictions, in the same units as the target?"

**Beginner example:** if predicting prices, and MAE = 62.8, that means on average, the predicted price is off by about **$62.8** from the real price (could be too high or too low — MAE doesn't distinguish direction).

**Formula in words:** take the difference between each actual and predicted value, make it positive (absolute value), then average all those differences.

```python
mae_numpy = np.mean(np.abs(y_predicted - y_test))
```
- `y_predicted - y_test` → the raw differences (errors), some positive, some negative.
- `np.abs(...)` → makes every difference positive (removes direction, keeps only "size" of the error).
- `np.mean(...)` → averages all those absolute errors into one number.
- This is exactly what `mean_absolute_error()` does internally — the manual version just makes the math visible.

#### Mean Squared Error (MSE)

- **What it measures:** similar to MAE, but **squares** each error before averaging.
- **Why square it?** Squaring makes **larger errors count disproportionately more** — a prediction off by 20 contributes far more to MSE than one off by 2 (since 20² = 400 vs. 2² = 4, a 100x difference, not just 10x). This makes MSE especially sensitive to big mistakes/outliers.

```python
mse_numpy = np.mean((y_predicted - y_test) ** 2)
```
- `(y_predicted - y_test) ** 2` → squares every error.
- `np.mean(...)` → averages the squared errors.

**MAE vs. MSE — when to care about which:**

| | MAE | MSE |
|---|---|---|
| Sensitivity to large errors | Treats all errors proportionally | Punishes large errors much more heavily |
| Units | Same as the target (e.g., dollars) | Squared units (e.g., dollars²) — harder to interpret directly |
| Use when... | A simple, interpretable "average miss" is wanted | Large mistakes are especially costly and should be penalized more |

#### R-squared (R²)

- **What it measures:** how much of the **variation** in the actual data the model successfully explains — essentially, "how much better is this model than just guessing the average every time?"
- **Range:** typically between 0 and 1 (though it *can* go negative — more on that below).
  - **R² = 1** → perfect predictions, the model explains 100% of the variation.
  - **R² = 0** → the model is no better than just always predicting the average value.
  - **R² < 0** → the model is performing **worse** than simply guessing the average every time — a red flag that something is wrong.

**Beginner analogy:** imagine not building a model at all, and just guessing "the average price" for every single product. R² tells you **how much of an improvement** the actual model provides over that lazy guess. R² = 0.85 means the model explains 85% of the pattern in prices; only 15% remains unexplained (noise, or missing information the model doesn't have).

---

### Reading the Actual Bootcamp Results — A Real (Imperfect) Example

The live results from the session:

```
MAE 62.83945798930878
MSE 5226.710614182623
R2 -0.004508745601351949
```

The "Actual vs. Predicted Prices" scatter plot showed predicted prices clustered in a **tight horizontal band** (~100–150), while actual prices spread widely (0–250) — the predictions barely changed regardless of the actual price, and didn't follow the red diagonal line (which represents "perfect prediction").

**What this tells us:**

- **R² is negative** (-0.0045) — this means the model performs **worse than just guessing the average price every time**. This is a strong signal something is fundamentally wrong.
- The scatter plot confirms it visually: predictions aren't tracking actual prices at all — they're clustered near a constant value.
- **Instructor's takeaway:** *"bad results/score obtained, due to bad data or maybe data choice, which again highlights the importance of the quality of data and feature engineering — having homogeneous data is important."*

**Why this likely happened:** the model was only given `size`, `color`, `shape`, `taste` — none of these features may actually have a strong real relationship with `price` in this dataset (it may have been intentionally designed this way as a teaching example). This is a direct, live demonstration of a core ML truth: **a model can only be as good as the relationship that actually exists between its features and its target.** If the input features don't meaningfully explain the output, no amount of algorithm tuning will fix it — this loops back to **feature engineering** being critical, not optional.

---

### Overfitting vs. Underfitting

| | Overfitting | Underfitting |
|---|---|---|
| **What happens** | Model memorizes the training data | Model is too simple to capture patterns |
| **Training performance** | Very good (looks great!) | Poor |
| **New/unseen data performance** | Poor | Poor (everywhere) |
| **Root cause** | Model is too complex, or trained too specifically on training data's quirks | Model is too simple to represent real patterns |

**Beginner analogy:**
- **Overfitting** = a student who memorizes the exact answers to last year's exam questions, word for word, but doesn't understand the underlying concept — they ace the *practice test* (training data) but fail the *real exam* (new/test data) because the questions are phrased differently.
- **Underfitting** = a student who barely studied at all and doesn't understand the subject well enough to answer *any* version of the question correctly — they do poorly on both the practice test and the real exam.

**How to tell overfitting/underfitting apart using MAE/MSE/R²:**

| Signal | Training Score | Test Score | Diagnosis |
|---|---|---|---|
| Overfitting | Very good (low error, high R²) | Much worse (high error, low/negative R²) | Big gap between training and test performance |
| Underfitting | Poor (high error, low R²) | Also poor (high error, low R²) | Both scores are bad — no real gap, just bad everywhere |
| Good balance | Reasonable | Reasonably close to training score | Small, acceptable gap — the ideal case |

**Slide's framing of a healthy model:**
- ✅ Not overfitting → reasonable errors (not "perfect on training, terrible on test")
- ✅ Not underfitting → captures the trend reasonably well
- ✅ Good balance → acceptable generalization

> **Note:** this framing describes a *generally healthy* model as the ideal target — but it's worth noting that the actual R² = -0.0045 result from the live coding example is a case of the model **not** achieving that healthy balance (as the instructor's own note about "bad results" confirms) — a good real-world reminder that even textbook steps don't guarantee a good model; the data itself has to support the task.

---

### Cross-Validation — A More Reliable Way to Evaluate

**The problem with a single train/test split:** only **one** measurement of performance is obtained, based on **one particular random split**. What if that one split happened to be a lucky (or unlucky) division of the data? The evaluation could be misleading just by chance.

**Cross-validation's solution:** instead of splitting once, split the data into **K parts (called "folds")**, and repeat the train/test process **K times**, rotating which fold is used for testing each time.

**Step-by-step (K=5):**

1. Split the dataset into 5 equal folds.
2. **Round 1:** Fold 1 = test, Folds 2–5 = training. Train and score.
3. **Round 2:** Fold 2 = test, Folds 1,3,4,5 = training. Train and score.
4. **Round 3:** Fold 3 = test, rest = training. Train and score.
5. ...continue through Fold 5.
6. **Final result:** average the performance scores across all 5 rounds.

**Why this is better:** every single row in the dataset gets used for **both** training and testing at some point (just never in the same round) — this gives a much more reliable, less "luck-dependent" measure of how well the model generalizes.

```python
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print(f'Cross-Validation Scores: {scores}')
print(f'Mean R-squared: {scores.mean()}')
```

- `cross_val_score(model, X, y, cv=5, scoring='r2')` automates the entire process above:
  - `cv=5` → use 5 folds (K=5).
  - `scoring='r2'` → measure performance using R² each round.
- Returns an **array of 5 scores** — one R² value per fold/round.
- `.mean()` → averages those 5 scores into a single overall estimate of the model's real-world performance — much more trustworthy than a single train/test split's result.

---

### Data Leakage

**Definition, in simple terms:** **Data leakage** happens when information from **outside the training data** (especially information that wouldn't be available at real prediction time) accidentally "leaks" into the training process — making the model appear to perform much better than it actually would in the real world.

**Beginner analogy:** imagine a student somehow saw the answer key **while** studying, without realizing it. They'd ace the practice test (because they secretly already knew the answers) — but this tells you nothing real about how well they understand the subject, and they'd fail a genuinely new exam.

**Common ways leakage happens:**

| Leakage Type | Example |
|---|---|
| **Leaking the target into the features** | Accidentally including a column that's directly derived from (or too closely related to) the value being predicted — e.g., including a "was_this_sold_at_a_discount" column that's only ever filled in *after* the sale price is known |
| **Preprocessing before splitting** | Calculating statistics (like average, min/max for scaling) using the **entire** dataset (train + test combined) before splitting — this lets information about the test set "leak" into the training process |
| **Duplicate/overlapping rows** | The same real-world entity appearing in both the training and test sets (e.g., the same customer's data split across both) |
| **Future information** | Using data that wouldn't actually be known at the time of prediction (e.g., using a customer's "total lifetime purchases" to predict whether their *first* purchase will happen) |

**Why it matters:** a model with leakage can show **excellent** metrics (high R², low MAE/MSE) during evaluation, but will **fail badly** once deployed on genuinely new, real-world data — because the "unfair advantage" it had during testing doesn't exist anymore. This is why the **order of operations matters**: split the data first (train/test), *then* do any preprocessing/scaling using only the training data's statistics, and apply that same transformation to the test set — never the other way around.

**Connecting back to the Pipeline concept:** this is actually one more reason Pipelines are valuable — when `cross_val_score(model, X, y, cv=5, ...)` is called with a Pipeline, scikit-learn automatically re-fits the preprocessing steps (like `OneHotEncoder`) **separately for each fold**, using only that fold's training data — helping avoid exactly this kind of leakage automatically.

---

**Summary — what this section covers:**

| Concept | Purpose |
|---|---|
| `train_test_split` | Splits data into training/testing sets, with proper shuffling |
| `test_size`, `random_state` | Controls split proportion and reproducibility |
| MAE | Average absolute prediction error, in original units |
| MSE | Average squared prediction error — penalizes large mistakes more |
| R² | How much better the model is than simply guessing the average |
| Overfitting | Model memorizes training data, fails on new data |
| Underfitting | Model too simple, fails on both training and new data |
| Cross-validation (`cross_val_score`) | More reliable evaluation by testing across multiple data splits |
| Data leakage | Information improperly "leaking" into training, causing misleadingly good results |

This section is where the report becomes most practical and honest about ML: it's not just about writing the code correctly — it's about **critically evaluating whether the model actually works**, and understanding *why* it might not (as the real R² = -0.0045 result in the bootcamp demonstrated firsthand).

---

*Next: further ML topics/sections to be added separately.*
