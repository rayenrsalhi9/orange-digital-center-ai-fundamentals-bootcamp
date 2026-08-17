# AI Fundamentals Bootcamp — Day 3: Full Machine Learning Workflow (CRISP-DM)

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 15, 2026

---

## 12. The ML Project Workflow — CRISP-DM

### The 6 Steps of Any ML Project

A **standard, repeatable methodology** for data/ML projects — commonly known as **CRISP-DM** (**CR**oss-**I**ndustry **S**tandard **P**rocess for **D**ata **M**ining). It's an industry-standard framework, not something specific to this bootcamp — used broadly across data science.

**The 6 phases, in order:**

| # | Phase | Simple Description |
|---|---|---|
| 1 | **Business Understanding** | What problem are we actually trying to solve, and why? |
| 2 | **Data Understanding** | What data do we have, and what does it tell us? |
| 3 | **Data Preparation** | Clean and transform the data into a usable, model-ready form |
| 4 | **Modeling** | Train one or more ML models on the prepared data |
| 5 | **Evaluation / Validation** | Measure how well the model actually performs |
| 6 | **Deployment** | Make the finished model usable in the real world |

**Beginner analogy:** think of it like building a house — you don't start pouring concrete before you understand *why* you're building it (business understanding), survey the land (data understanding), prepare the foundation (data preparation), build the structure (modeling), inspect it (evaluation), and finally hand over the keys (deployment). Skipping steps, or doing them out of order, tends to produce a broken result.

> **Important nuance:** CRISP-DM isn't strictly linear in practice — you often loop back (e.g., evaluation reveals the data needs more cleaning, sending you back to step 3). But as a *learning* framework, thinking of it as 6 ordered steps is the right starting mental model.

---

## 13. Structured vs. Unstructured Data (Revisited)

This was briefly introduced back in Day 1 (Section 1), but worth reinforcing here since it directly affects **how** data gets prepared and stored in a real project:

| Type | Description | Example |
|---|---|---|
| **Structured Data** | Organized into rows/columns, fits neatly into tables | The Titanic dataset — passengers as rows, attributes (age, sex, fare...) as columns |
| **Unstructured Data** | No predefined format | Images, free text, audio |
| **Semi-structured Data** | Some organization, not strictly tabular | JSON, XML |

**Why it matters for this project:** the Titanic dataset is a clean example of **structured data** — this is precisely why classic ML models (Decision Trees, Random Forest, etc.) work well on it directly, without needing the more complex preprocessing unstructured data (like images) would require.

---

## 14. ETL vs. ELT

Before a project even reaches "Data Understanding," the data usually needs to get **from its original source into a place where it can be analyzed**. Two common strategies:

### ETL — Extract, Transform, Load

1. **Extract** — pull raw data from its source (a database, an API, files, etc.)
2. **Transform** — clean, reshape, and process the data *before* storing it
3. **Load** — save the already-transformed data into its final destination (e.g., a data warehouse)

### ELT — Extract, Load, Transform

1. **Extract** — same as above
2. **Load** — store the **raw, untransformed** data into the destination first
3. **Transform** — clean and process the data *afterward*, directly inside the destination system

### The Key Difference

| | ETL | ELT |
|---|---|---|
| When transformation happens | Before loading | After loading |
| What gets stored | Only cleaned/transformed data | Raw data (and often transformed versions too) |
| Typical use case | Traditional data warehouses with limited processing power | Modern cloud data warehouses with powerful built-in processing |
| Flexibility | Less — if requirements change, you may need to re-extract | More — raw data is always there to re-transform differently later |

**Simple way to remember it:** ETL cleans the data *before* putting it away; ELT dumps everything in first, and cleans it up *afterward*, right where it's stored.

> **How this connects to the bootcamp project:** loading the Titanic dataset via `sns.load_dataset('titanic')` is a simplified stand-in for the "Extract + Load" step — pulling in the raw dataset. Everything done afterward (`.fillna()`, dropping columns, encoding) is the **Transform** step — done here *after* loading, which technically mirrors an ELT-style flow, even though this is a small teaching example rather than a full data pipeline.

---

## 15. A Brief Note on Scrum

- **Scrum** is an **Agile project management framework**, commonly used in software (and data) teams to organize work into short, iterative cycles called **sprints** (usually 1–4 weeks).
- Real-world ML projects aren't just "run the code once" — they're managed as ongoing projects, often using Scrum-style practices (sprint planning, daily standups, reviews) alongside a methodology like CRISP-DM.

**Quick reference (just enough to know the vocabulary):**

| Term | Meaning |
|---|---|
| **Sprint** | A fixed, short time period (e.g., 2 weeks) to complete a set of tasks |
| **Standup** | A brief daily check-in on progress/blockers |
| **Backlog** | The list of upcoming tasks/features to work on |
| **Sprint Review** | End-of-sprint meeting to show completed work |

> This is tangential to the ML content itself, but useful to know as the *project management wrapper* around how real ML work actually gets done in a team setting.

---

## 16. Full ML Project Walkthrough — Titanic Dataset (Kaggle)

Mapping the bootcamp code to each CRISP-DM phase. The dataset: the classic **Titanic dataset** — passenger records, with the goal of predicting whether a passenger **survived** or not.

### 16.1 Business Understanding

- **The question being answered:** "Can we predict whether a given Titanic passenger survived, based on their characteristics (age, sex, class, fare, etc.)?"
- Since the target (`survived`) is a **category** (0 = did not survive, 1 = survived), this is a **Classification** problem (recall Section 9.12's decision trick: "output is a category → classification").

### 16.2 Data Understanding

**Part 1 — from Kaggle's dataset description (outside the code):** understanding what each column *means* before touching any code — e.g., knowing that `pclass` represents passenger travel class (1st/2nd/3rd), `sibsp` = number of siblings/spouses aboard, `parch` = number of parents/children aboard. This kind of domain knowledge is just as important as the code itself — cleaning or engineering features well requires understanding what they represent.

**Part 2 — from the Python code:**

```python
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = sns.load_dataset('titanic')
```

- New here: **`seaborn`** (`sns`) — a data visualization library built on top of Matplotlib, offering nicer-looking, more convenient statistical charts, and also offering a **built-in practice dataset** (used here).
- `sns.load_dataset('titanic')` — Seaborn conveniently ships with several famous example datasets, including Titanic, loadable with one line (no need to manually download a CSV for this one).

```python
df.head()
df.shape
df.info()
```

- Same inspection tools from Day 1: preview rows, check dimensions (`.shape` → rows × columns), and check types/missing values (`.info()`).

**Visual exploration — correlation matrix:**

```python
numeric_df = df.select_dtypes(include=np.number)
correlation = numeric_df.corr()

sns.heatmap(correlation, annot=True)
plt.title('Correlation Matrix')
plt.show()
```

- `df.select_dtypes(include=np.number)` — filters the DataFrame to keep only **numeric** columns (correlation only makes sense between numbers).
- `.corr()` — calculates the **correlation** between every pair of numeric columns: a value between -1 and 1 showing how strongly two columns move together.
  - **+1** → perfectly move together (as one increases, so does the other)
  - **-1** → perfectly move opposite (as one increases, the other decreases)
  - **0** → no relationship
- `sns.heatmap(..., annot=True)` — visualizes this correlation table as a color-coded grid, with the actual numbers overlaid (`annot=True` = "annotate with values").
- **Why this matters:** helps spot which features might actually be useful for predicting `survived` *before* building any model — e.g., if `pclass` correlates strongly (negatively) with `survived`, that's an early hint that passenger class matters.

**Visual exploration — survival counts:**

```python
sns.countplot(data=df, x='survived')
plt.title('Survived Count')
plt.show()
```
- `countplot` — a bar chart showing **how many rows fall into each category** of a column — here, how many passengers survived (1) vs. didn't (0).

```python
sns.countplot(data=df[df['survived'] == 0], x='pclass')
```
- First **filters** to only non-survivors (`df['survived'] == 0`), then counts how many belonged to each passenger class — answering "among those who didn't survive, which class were they mostly in?"

```python
sns.countplot(data=df, x='pclass', hue='survived')
```
- `hue='survived'` — instead of filtering, this **splits each bar by an extra category**, showing survivors and non-survivors **side-by-side within each class** — a more complete comparison than the filtered version above (able to compare *both* groups at once, per class).

```python
sns.countplot(data=df, x='sex', hue='survived')
```
- Same technique, exploring survival by `sex` — a well-known real pattern in this dataset (women had notably higher survival rates), useful to visually confirm before modeling.

> **This entire block is "Data Understanding" in action:** exploring the data visually to build intuition about which features might matter, *before* committing to any cleaning or modeling decisions.

### 16.3 Data Preparation

This is the **largest phase** in most real ML projects — and it shows here too.

**Dropping irrelevant/redundant columns:**

```python
df.drop([
    'alive',
    'class',
    'embark_town',
    'deck',
    'who',
    'adult_male',
    'alone'
], axis=1, inplace=True)
```

- These columns were removed because they're either:
  - **Redundant** — `alive` is just `survived` written as text ("yes"/"no") instead of 0/1; `class` duplicates `pclass`; `adult_male`/`who`/`alone` overlap with information derivable from `sex`/`age`/`sibsp`/`parch`.
  - **Too much missing data or not useful enough** — `deck` has a large number of missing values in this dataset.
- `axis=1` → tells `.drop()` these are **columns** being removed (not rows); `axis=0` would mean rows.
- **Why this matters:** removing redundant/duplicate information prevents the model from being confused by columns that don't add new information — and can also help avoid a subtle version of **data leakage** (Section 11) if a column is *too* directly derived from the target.

**Handling missing values:**

```python
df.fillna(df['age'].median(), inplace=True)
```
- `.fillna(value)` — fills in missing (`NaN`) values with a specified value.
- `df['age'].median()` — the **median** (middle value when sorted) of the `age` column.
- **Why median, not mean?** The median is more resistant to outliers/skew — if a few passengers had unusually extreme ages, the mean could be pulled off-center, while the median stays representative of the "typical" passenger.

```python
df.fillna(df['embarked'].mode()[0], inplace=True)
```
- `.mode()` — the **most frequently occurring value** in a column (useful for categorical data, where "average" doesn't make sense).
- `[0]` — `.mode()` can technically return multiple values if there's a tie for most common; `[0]` grabs the first one.
- **Why mode here?** `embarked` is categorical (port letters like S/C/Q) — text can't be averaged, so the most common value is used as a reasonable "best guess" replacement.

> **Simple rule of thumb:** fill missing **numerical** data with median (or mean), fill missing **categorical** data with mode.

**Feature Engineering — creating new, more useful columns:**

```python
df['family_size'] = df['sibsp'] + df['parch'] + 1
```
- A direct application of **Feature Engineering** (Section 10): instead of using `sibsp` (siblings/spouses) and `parch` (parents/children) separately, combining them into one more meaningful feature — **total family size aboard** (the `+ 1` accounts for the passenger themself).
- **Why this can help:** family size as a single number might be a more directly useful predictor than two separate, smaller pieces of information — a simpler, more interpretable pattern for the model to learn from.

```python
df['is_alone'] = df['family_size'] == 1
```
- Another engineered feature: a simple **True/False** flag for whether the passenger was traveling completely alone (family size of exactly 1 = just themselves).
- This is a common real-world insight in the Titanic dataset: passengers traveling alone had different survival patterns than those with family.

**Encoding categorical data:**

```python
data = pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True)
```

- `pd.get_dummies()` is Pandas' built-in function for **One-Hot Encoding** (Section 10) — converting categorical columns into 0/1 numeric columns, without needing scikit-learn's `OneHotEncoder` directly.
- `columns=['sex', 'embarked']` — specifies which columns to encode.
- `drop_first=True` — an important detail: this **drops the first category's column** to avoid redundancy. For example, if `sex` has only two values (`male`/`female`), only **one** column is needed (`sex_male`, say) — if `sex_male = 0`, that already implies the passenger is female; a separate `sex_female` column would just be the exact opposite of `sex_male` (perfectly redundant information).

> **Note:** the bootcamp code used `.fillna()` and `pd.get_dummies()` as **manual, separate steps** directly on the DataFrame, rather than wrapping them inside a scikit-learn `Pipeline` with `ColumnTransformer`/`OneHotEncoder`. Manual steps are fine for learning and quick exploration, but the **production-grade equivalent** of these exact steps is covered in Section 16.9 below.

**Splitting inputs and target:**

```python
X = data.drop('survived', axis=1)
y = data['survived']
```
- Same familiar pattern: `X` = everything except the target, `y` = the target column (`survived`) alone.

### 16.4 Modeling — Decision Tree

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- Same reliable, shuffled 80/20 split from Section 11.

```python
from sklearn.tree import DecisionTreeClassifier

decision_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
decision_tree.fit(X_train, y_train)
```

**What is a Decision Tree?**

- A **Decision Tree** is a model that makes predictions by asking a **sequence of yes/no questions** about the features, branching deeper based on each answer, until it reaches a final prediction.
- **Beginner analogy:** think of the classic "20 Questions" game — "Is the passenger male?" → if yes, "Was their fare below $10?" → if yes, "Prediction: did not survive" — each question narrows down the answer, branch by branch, until landing on a final guess.
- The word "Classifier" in `DecisionTreeClassifier` confirms this is being used for **classification** (predicting a category — survived or not), not regression.

**What is `max_depth`, and how does it relate to overfitting?**

- `max_depth=4` limits **how many levels of yes/no questions** the tree is allowed to ask before making a final decision.
- Decision Trees are naturally very **prone to overfitting** if left unrestricted. Without a `max_depth` limit, a tree can keep asking questions until it perfectly separates every single training example — effectively **memorizing** the training data (recall overfitting from Section 11: "model memorizes the training data → performs very well on training but poorly on new data").
- **`max_depth` is a form of "tuning"** — work in ML is largely about parameters, and changing them affects the results obtained. Limiting depth forces the tree to stay simpler/more general, trading a bit of training accuracy for better real-world generalization.

### 16.5 Evaluation / Validation — Classification Metrics

This falls under **Phase 5 of CRISP-DM: Validation**. In this phase, the model is evaluated using accuracy, precision, recall, and the confusion matrix, to understand both its overall performance and the types of prediction errors it makes.

**Clarifying which metrics belong to which type of target:**

| Target Type | Correct Metrics | Why |
|---|---|---|
| **Numerical target** (e.g., predicting `price`, a continuous number) | **MAE, MSE, R²** | These measure the *size* of a numeric prediction error — meaningless for categories |
| **Categorical target** (e.g., predicting `survived`, a category: 0 or 1) | **Accuracy, Precision, Recall, F1 Score** | These measure how often/well categories were correctly classified — meaningless for continuous numbers |

This matches the actual code exactly: `survived` is categorical (0/1), so the code correctly uses `accuracy_score`, `precision_score`, `recall_score`, `f1_score` — **not** MAE/MSE/R² (those were used back in Section 11 for the *numerical* `price` prediction).

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print(f'Accuracy: {accuracy_score(y_test, decision_tree.predict(X_test))}')
print(f'Precision: {precision_score(y_test, decision_tree.predict(X_test))}')
print(f'Recall: {recall_score(y_test, decision_tree.predict(X_test))}')
print(f'F1 Score: {f1_score(y_test, decision_tree.predict(X_test))}')
```

**What each classification metric means, in simple terms:**

| Metric | Formula | Question It Answers |
|---|---|---|
| **Accuracy** | Correct predictions ÷ total predictions | "Out of all predictions, how many were correct overall?" |
| **Precision** | `TP / (TP + FP)` | "When the model predicted 'survived', how often was it actually right?" |
| **Recall** | `TP / (TP + FN)` | "Out of all passengers who actually survived, how many did the model correctly catch?" |
| **F1 Score** | Balance between Precision & Recall | A single balanced score, useful when a trade-off between both is wanted |
| **Support** | Number of actual samples per class | Comes directly from the confusion matrix rows |

**Beginner analogy for Precision vs. Recall:** imagine a metal detector searching a beach for coins.
- **High Precision, low Recall:** it only beeps when very confident — every beep is truly a coin (no false alarms), but it misses a lot of real coins buried nearby.
- **High Recall, low Precision:** it beeps constantly at anything metallic — it finds almost every coin, but also triggers on bottle caps and other junk (lots of false alarms).
- **F1 Score** balances both — useful when both not missing real cases *and* not crying wolf too often matter.

**Why Accuracy alone can be misleading:** if only 10% of passengers survived, a model that *always* predicts "did not survive" would still be 90% "accurate" — while being completely useless. This is exactly why Precision/Recall/F1 exist — to catch cases where accuracy alone hides poor real performance, especially on **imbalanced** data (when one category is much more common than the other).

```python
print(classification_report(y_test, y_predicted))
```
- `classification_report()` — a convenient all-in-one summary, printing Precision, Recall, F1, and support (row counts) for **each class**, plus overall accuracy — instead of calling each metric function separately.

**Visualizing the tree itself:**

```python
from sklearn.tree import plot_tree

plot_tree(decision_tree, filled=True, feature_names=X.columns, class_names=['Not Survived', 'Survived'])
```
- `plot_tree()` draws the actual decision tree structure visually — every branching question, all the way down to `max_depth=4`.
- `filled=True` — colors each box based on the majority class at that point, making the tree easier to read at a glance.
- **Why this matters:** unlike many ML models, Decision Trees are highly **interpretable** — the exact logic the model used to arrive at a prediction can be read directly, which is valuable when explaining decisions to non-technical stakeholders.

### Understanding the Confusion Matrix — With Real Numbers

```python
cm = confusion_matrix(y_test, y_predicted)

sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
```

A **Confusion Matrix** is a table that breaks down predictions into 4 exact categories, comparing what was **predicted** vs. what **actually** happened. The instructor's slide provided a concrete worked example:

| | Predicted: Survived | Predicted: Not Survived |
|---|---|---|
| **Actual: Survived** | ✅ **True Positive (TP) = 81** — survived & predicted survived | ❌ **False Negative (FN) = 26** — predicted not, actually survived |
| **Actual: Not Survived** | ❌ **False Positive (FP) = 19** — predicted survived, actually not | ✅ **True Negative (TN) = 136** — not survived & predicted not |

**Walking through the calculations with these real numbers:**

- **Precision** = TP / (TP + FP) = 81 / (81 + 19) = 81 / 100 = **0.81** → when the model predicted "survived," it was correct 81% of the time.
- **Recall** = TP / (TP + FN) = 81 / (81 + 26) = 81 / 107 ≈ **0.757** → the model correctly caught about 75.7% of all passengers who actually survived.
- **Support** for "Survived" class = TP + FN = 81 + 26 = **107** (total actual survivors in this test set).
- **Support** for "Not Survived" class = FP + TN = 19 + 136 = **155** (total actual non-survivors).

**Why walking through real numbers like this helps:** it turns the abstract formulas into something concrete — showing exactly *which* box in the confusion matrix each metric pulls from, and why Precision and Recall can tell different stories even on the same predictions (here, Precision is slightly higher than Recall — meaning the model is a bit more "cautious/correct" when it does predict survival, but still misses a meaningful chunk of actual survivors).

- `fmt='d'` — formats the annotated numbers as plain integers (no decimals), since these are simple counts.
- **Why it's useful beyond a single accuracy number:** it shows exactly **what kind of mistakes** the model makes — e.g., does it tend to wrongly predict survival too often (false positives), or wrongly predict death too often (false negatives)? A single accuracy score can't tell you that.

### 16.6 Improving the Model — Random Forest

```python
from sklearn.ensemble import RandomForestClassifier

random_forest = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
random_forest.fit(X_train, y_train)
```

**What is Random Forest?**

- A **Random Forest** is an **ensemble** model — instead of building *one* Decision Tree, it builds **many** Decision Trees (`n_estimators=100` → 100 trees here), each trained on a slightly different random subset of the data/features, then **combines their predictions** (e.g., by majority vote for classification).
- **Beginner analogy:** instead of asking *one* expert for their opinion (one Decision Tree), imagine asking **100 different experts**, each with a slightly different perspective (trained on different random slices of the data), and going with the **majority answer**. This tends to be far more reliable than trusting any single opinion — individual mistakes/biases get "averaged out" across the group.
- **Why this generally beats a single Decision Tree:** a lone Decision Tree can be unstable and prone to overfitting to the quirks of its specific training data; averaging many trees (each seeing slightly different data) smooths out those individual quirks, generally improving generalization (recall Section 11's overfitting discussion).

```python
print(f'Accuracy: {accuracy_score(y_test, random_forest.predict(X_test))}')
# ... same 4 metrics as before
```
- Evaluated with the exact same classification metrics as the Decision Tree — allowing a fair, direct comparison between the two models' real performance.

### 16.7 Improving Further — XGBoost

```python
%pip install xgboost
from xgboost import XGBClassifier

xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.2, max_depth=5, random_state=42)
xgb_model.fit(X_train, y_train)
```

**What is XGBoost?**

- **XGBoost** ("eXtreme Gradient Boosting") is another ensemble method — but instead of building many trees **independently** (like Random Forest) and averaging them, it builds trees **sequentially**, where **each new tree tries specifically to correct the mistakes of the previous ones**.
- **Beginner analogy:** imagine a team of tutors, where the second tutor specifically focuses on the exact problems the first tutor's student got wrong, and the third tutor hones in on whatever *that* student still struggles with — each new tutor deliberately targets the group's remaining weak spots, rather than teaching independently from scratch.
- **New parameter — `learning_rate=0.2`:** controls **how much each new tree is allowed to correct** the previous mistakes at once. A smaller learning rate makes more careful/gradual improvements (often more accurate but slower to train), while a larger one adjusts more aggressively.

**Random Forest vs. XGBoost — quick comparison:**

| | Random Forest | XGBoost |
|---|---|---|
| How trees are built | Independently, in parallel | Sequentially, each correcting the last |
| Core idea | "Wisdom of the crowd" — average many independent opinions | "Iterative improvement" — each step specifically fixes previous errors |
| Generally | Simpler, faster to tune, very solid baseline | Often more accurate with proper tuning, but more parameters to tune carefully |

- Same evaluation pattern applied again (accuracy, precision, recall, F1, confusion matrix) — allowing direct, apples-to-apples comparison across **all three models** (Decision Tree → Random Forest → XGBoost), each an incremental improvement in modeling sophistication.

### 16.8 Deployment — Exporting the Trained Model

```python
import pickle

with open('titanic_model.pkl', 'wb') as file:
    pickle.dump(xgb_model, file)

with open('titanic_model_features.pkl', 'wb') as file:
    pickle.dump(X.columns, file)
```

**What is `pickle`?**

- `pickle` is Python's built-in tool for **serialization** — converting a Python object (like a trained model) into a file that can be **saved to disk** and **loaded back later**, without needing to retrain from scratch every time.
- `'wb'` — opens the file in **write, binary mode** (`w` = write, `b` = binary — model files aren't plain text).
- `pickle.dump(object, file)` — writes the object into that file.
- Saving `X.columns` separately (as `titanic_model_features.pkl`) ensures that later, when loading the model to make new predictions, the **exact column names/order** the model expects are known — critical, since a trained model expects input in the exact same shape/format it was trained on.

**What is `joblib`, and how is it different?**

```python
import joblib

joblib.dump(xgb_model, 'titanic_model.joblib')
xgb_model_loaded = joblib.load('titanic_model.joblib')
xgb_model_loaded.predict(X_test)
```

- `joblib` is another serialization tool, functionally very similar to `pickle` — save an object, load it back later. Both `pickle` and `joblib` accomplish the same core task.
- **Key practical difference:** `joblib` is generally **more efficient for objects containing large NumPy arrays** (which trained ML models often are internally) — it's the more commonly recommended choice specifically within the ML/scikit-learn ecosystem for this reason, even though `pickle` would technically also work.

**Future use of the exported model — why this step matters:**

- Training a model can take real time and computing resources — retraining from scratch every single time a prediction is needed isn't practical.
- Once exported (`.pkl` or `.joblib`), the trained model becomes a **portable, reusable artifact** — it can be:
  - Loaded into a **web application or API**, so a website can accept new passenger info and return a live survival prediction.
  - Shared with teammates without sharing the original training code/data.
  - Deployed onto a server, embedded in a mobile app's backend, or used in a scheduled batch job.
- This is the literal bridge between "a model that works in a notebook" and "a model doing real work in a real application" — the **Deployment** phase of CRISP-DM.

### 16.9 The "Production" Version — Pipeline + ColumnTransformer

This directly addresses the manual-vs-production distinction flagged in Section 16.3. The instructor's slide showed exactly what a production-style version of the same data preparation looks like:

```python
# Select useful columns
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target = "survived"

X = df[features]
y = df[target].astype(int)  # convert target to integers if needed

# Separate numeric and categorical columns
numeric_features = ["age", "sibsp", "parch", "fare", "pclass"]
categorical_features = ["sex", "embarked"]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])
```

**Breaking this down, comparing directly to the manual version used earlier:**

| Manual version (Section 16.3) | Production version (this slide) |
|---|---|
| `df.fillna(df['age'].median(), inplace=True)` | `SimpleImputer(strategy="median")` inside a `Pipeline` |
| `df.fillna(df['embarked'].mode()[0], inplace=True)` | `SimpleImputer(strategy="most_frequent")` inside a `Pipeline` |
| `pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True)` | `OneHotEncoder(handle_unknown="ignore")` inside a `Pipeline` |
| Steps applied directly to the full DataFrame, in sequence, by hand | Steps wrapped in `Pipeline`/`ColumnTransformer` objects, applied automatically |

**What's new here, piece by piece:**

- **`SimpleImputer`** (imported back in Section 10, but unused until now) — scikit-learn's built-in tool for filling missing values, doing programmatically what `.fillna()` did manually.
  - `strategy="median"` → fills missing numeric values with the column's median (same logic as `df['age'].median()`, just handled inside a reusable object instead of a one-off calculation).
  - `strategy="most_frequent"` → fills missing categorical values with the most common value (same logic as `.mode()[0]`).
- **Two separate mini-`Pipeline`s** (`numeric_transformer` and `categorical_transformer`) — since numeric and categorical columns need *different* treatment (impute-then-nothing-else vs. impute-then-encode), each gets its own small pipeline chaining the right steps together.
- **`ColumnTransformer`** (introduced back in Section 10) ties it all together — routing `numeric_features` through `numeric_transformer`, and `categorical_features` through `categorical_transformer`, all in a single object.

**Why this "production" approach is genuinely better, not just fancier:**

1. **No manual, error-prone repetition** — `.fillna()` and `pd.get_dummies()` were applied once, by hand, to the whole dataset. Applying the *exact same* cleaning steps to brand-new data (e.g., a new passenger to predict on) would require remembering and manually repeating every step correctly.
2. **Prevents data leakage** (Section 11) — when this whole `preprocessor` is wrapped inside a full `Pipeline` with a model and used in `cross_val_score` or `train_test_split`, the imputer's median/most-frequent values get calculated **only from the training fold each time** — not leaked in from data the model shouldn't have seen yet. The manual version calculated `.median()` and `.mode()` from the **entire dataset before splitting**, which is a mild form of data leakage in the strict sense.
3. **Reusable and shareable** — the entire `preprocessor` object can be saved, reused, or handed to teammates, guaranteeing identical preprocessing every time — directly connecting to the `pickle`/`joblib` export step (Section 16.8): in a real production setting, the *entire* Pipeline (preprocessing + model together) would typically be exported, not just the raw model, so new raw data can be fed in directly without needing to manually redo the cleaning steps first.

> **Takeaway:** the bootcamp's manual approach (`.fillna()`, `pd.get_dummies()`) was a great way to *see* each step individually and understand what's happening — but the Pipeline/ColumnTransformer version is what would actually be used in a real, production-grade ML project, for the same reasons a `Pipeline` mattered back in Section 10: consistency, safety against leakage, and reusability.

---

**Summary — what this section covers:**

| Concept | Purpose |
|---|---|
| CRISP-DM (6 steps) | Standard methodology for structuring any data/ML project |
| Structured vs. unstructured data | Determines how data can be processed and stored |
| ETL vs. ELT | Two strategies for moving/transforming data into a usable location |
| Scrum | Agile project management framework, wrapping around the technical work |
| Correlation matrix / heatmap | Visual tool to spot relationships between numeric features early |
| `.fillna()` (median/mode) | Handling missing values appropriately by data type |
| Feature engineering (`family_size`, `is_alone`) | Creating new, more informative columns from existing ones |
| `pd.get_dummies()` | Manual one-hot encoding of categorical columns |
| Decision Tree + `max_depth` | An interpretable model, tuned to avoid overfitting |
| Accuracy / Precision / Recall / F1 / Support | Correct evaluation metrics for classification (categorical) targets |
| Confusion Matrix (with worked numeric example) | Detailed breakdown of correct/incorrect predictions by type |
| Random Forest | Ensemble of independently trained trees, combined by majority vote |
| XGBoost | Ensemble of sequentially trained trees, each correcting previous errors |
| `pickle` / `joblib` | Saving a trained model to reuse later, without retraining |
| `Pipeline` + `ColumnTransformer` + `SimpleImputer` | The production-grade way to structure the same data preparation steps |

This section completes the full ML project lifecycle — from raw data to a deployable, reusable model — tying together nearly every concept covered across all three days into one coherent, real, hands-on example.
