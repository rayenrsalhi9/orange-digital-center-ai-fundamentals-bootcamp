# AI Fundamentals Bootcamp — Day 1: Pandas

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 13, 2026

---

## 6. Pandas

### What is Pandas?

- **Pandas** is a library built on top of NumPy, designed for working with **labeled, tabular data** — think spreadsheets or SQL tables, but inside Python.
- While NumPy arrays are just numbers in a grid, Pandas adds **row and column labels**, mixed data types per column, and tools specifically for real-world messy data (CSV files, missing values, dates, grouping, filtering).
- Imported conventionally as:

```python
import pandas as pd
```

### Core Data Structures — DataFrame & Series

```python
df = pd.DataFrame({
    'Name': ["Fedi", "Ahmed", "Eya"],
    'Age': [26, 19, 24],
    'Score': [15, 15.5, 16]
})
```

- A **DataFrame** is the main Pandas structure — a 2D table with labeled columns and rows, built here from a Python dictionary (keys → column names, values → column data).
- `type(df)` → `<class 'pandas.core.frame.DataFrame'>`

```python
sr = pd.Series([15, 16, 17])
```

- A **Series** is a single column — a 1D labeled array. A DataFrame is essentially a collection of Series sharing the same row index.
- `type(sr)` → `<class 'pandas.core.series.Series'>`

**Relationship:** DataFrame = table (2D), Series = single column (1D). Selecting one column from a DataFrame returns a Series.

### Loading Real Data — `read_csv`

```python
df = pd.read_csv('train.csv')
```

- Reads a CSV file directly into a DataFrame — this is the practical equivalent of the "basic file handling" (`open()`) refresher from Section 4.4, but automated: Pandas parses rows/columns, detects types, and builds the table for you.

### First Look at a Dataset

```python
df.head()
```
- Shows the **first 5 rows** by default — a quick sanity check of what the data looks like.

```python
df.columns
```
- Lists all column names in the DataFrame.

```python
df.info()
```
- Gives a summary: number of rows, each column's name, non-null count, and data type (`dtype`). Useful for immediately spotting missing values or wrong types.

```python
df.describe()
```
- Generates summary **statistics** (count, mean, std deviation, min, max, quartiles) for numeric columns — a fast way to understand the data's distribution.

```python
df["Sales"].plot()
```
- Selecting a column (`df["Sales"]`) returns a Series, and `.plot()` draws a quick line chart of its values — useful for spotting trends at a glance before deeper analysis.

### Renaming Columns

```python
new_columns = ['row_id', 'order_id', 'order_date', 'ship_date', 'ship_mode',
       'customer_id', 'customer_name', 'segment', 'country', 'city', 'state',
       'postal_code', 'region', 'product_id', 'category', 'sub_category',
       'product_name', 'sales']
df.columns = new_columns
```

- Directly reassigns all column names at once — replacing the original (likely messier, spaced/capitalized) headers with clean, lowercase, snake_case names — a common first cleanup step.

```python
# df.rename({...}, inplace=True)
```

- Shown as a commented alternative: `.rename()` lets you rename **specific** columns individually via a dictionary (`old_name: new_name`), instead of replacing the entire column list. `inplace=True` means the change applies directly to `df` without needing to reassign it.

### Working with Dates

```python
df["order_date"] = pd.to_datetime(df['order_date'], format="%d/%m/%Y")
df["ship_date"] = pd.to_datetime(df['ship_date'], format="%d/%m/%Y")
```

- `pd.to_datetime()` converts text (strings) into actual **datetime objects**, so Pandas understands them as dates — not just plain text.
- `format="%d/%m/%Y"` tells Pandas the exact text pattern to expect (day/month/year), avoiding misreading dates (e.g., confusing day and month).
- After this, `df.info()` would show `datetime64` as the dtype for these columns instead of `object` (text).

```python
df["order_year"] = df["order_date"].dt.year
```

- `.dt` is a special accessor for datetime columns, unlocking date-specific properties.
- `.dt.year` extracts just the year from each date, creating a brand-new column (`order_year`) from an existing one — a common **feature engineering** step (deriving new useful columns from existing data).

### DataFrame vs. Series — Practical Confirmation

```python
# type(df) => pandas.core.frame.DataFrame
# type(df["sales"]) => pandas.core.series.Series
```

- Confirms the earlier point directly: the whole table is a DataFrame, but pulling a single column (`df["sales"]`) gives back a Series.

```python
df["customer_name"]
```
- Selects and displays the `customer_name` column (returns a Series).

```python
# df[0] => KeyError: 0
```
- Important distinction: `df[0]` fails, because square brackets on a DataFrame expect a **column name** (label), not a numeric position. Pandas doesn't assume you mean "the first column" — you must use `.iloc` for position-based access (next).

### Selecting Rows — `.iloc` vs `.loc`

```python
df.iloc[0]
```
- `.iloc` = **integer-location** based indexing — selects by numeric position, like a list index. `df.iloc[0]` grabs the first row (returned as a Series, with column names as its index).

```python
df.iloc[:2]
```
- Selects the first 2 rows (rows at position 0 and 1) — same slicing logic as Python lists.

```python
df.loc[:2, ["customer_id", "customer_name"]]
```
- `.loc` = **label-based** indexing — selects by row/column *labels*, not position.
- `df.loc[:2, [...]]` selects rows **through label `2`** (inclusive — a key difference from `.iloc`, which excludes the end) and only the specified columns.

```python
df.iloc[0:2, 0:2]
```
- `.iloc` with both row and column ranges — selects rows 0–1 and columns 0–1, purely by position (end excluded, like standard Python slicing).

**Key distinction:**

| | Based on | End of range | Example |
|---|---|---|---|
| `.iloc` | Position (integer) | Excluded | `df.iloc[0:2]` → rows 0,1 |
| `.loc` | Label (name/index value) | **Included** | `df.loc[:2]` → rows up to and including label 2 |

### Selecting Multiple Columns — Building Sub-tables

```python
customer_df = df[["customer_id", "customer_name"]]
order_df = df[["order_id", "order_date", "ship_date", "ship_mode", "order_year", "customer_id", "product_id", "postal_code"]]
product_df = df[["product_id", "category", "product_name"]]
address_df = df[["postal_code", "country", "city", "state", "region"]]
category_df = df[["category", "sub_category"]]
```

- Passing a **list of column names** inside `df[[...]]` selects multiple columns at once, returning a new DataFrame (not a Series, since it's more than one column).
- Here, this is used to **split one big table into smaller, focused tables** — each representing a distinct real-world entity (customers, orders, products, addresses, categories). This mirrors how a relational database is normalized into separate tables linked by IDs (`customer_id`, `product_id`, `postal_code`).

### Filtering Rows with a Mask

```python
mask = df["order_year"] == 2017 # stretching / broadcasting
df[mask]
```

- Same masking concept from NumPy: `df["order_year"] == 2017` compares every value in that column to `2017`, producing a Series of `True`/`False` (this is the "stretching/broadcasting" comment — comparing a whole column to a single value).
- `df[mask]` then returns only the rows where the mask is `True` — i.e., only orders from 2017.
- `mask` on its own would just display the True/False Series, one per row.

### Exporting Data — `to_csv`

```python
customer_df.to_csv("customer.csv", index=False)
order_df.to_csv("order.csv", index=False)
product_df.to_csv("product.csv", index=False)
address_df.to_csv("address.csv", index=False)
category_df.to_csv("category.csv", index=False)
```

- `.to_csv()` writes a DataFrame back out to a CSV file.
- `index=False` prevents Pandas from writing its internal row numbers as an extra column in the file — keeping the output clean, matching only the actual data columns.

### Dropping Columns (commented, shown as reference)

```python
# df.drop(columns=["sales"], inplace=True)
```

- `.drop(columns=[...])` removes specified column(s). `inplace=True` applies the change directly to `df`.

---

### Merging Tables — `pd.merge()`

```python
# merged_df = pd.merge(order_df, customer_df, on="customer_id", how="inner")
# merged_df = pd.merge(merged_df, product_df, on="product_id", how="inner")
# merged_df = pd.merge(merged_df, address_df, on="postal_code", how="left")
# merged_df = pd.merge(merged_df, category_df, on="category", how="inner")
```

- `pd.merge()` joins two DataFrames together based on a shared column (`on=...`) — like an SQL `JOIN`.
- This is essentially reversing the earlier split — reconstructing the full table from the smaller normalized ones, demonstrating both directions of table splitting/joining.
- The `how=...` argument controls the **join type**, which decides which rows survive when there isn't a perfect match on both sides. This is explained in detail below, since the instructor spent extra time on it.

### Join Types — Explained with Simple Tables

**The core idea:** you have two tables that share a common column (like `customer_id`), and you want to combine them into one. The **join type** decides *which rows survive* when there isn't a perfect match on both sides.

#### Example Tables

**Table A — Customers**

| customer_id | name |
|---|---|
| 1 | Fedi |
| 2 | Ahmed |
| 3 | Eya |

**Table B — Orders**

| customer_id | product |
|---|---|
| 1 | Laptop |
| 2 | Mouse |
| 4 | Keyboard |

Notice:
- Customer `3` (Eya) has **no order**.
- The order for customer `4` has **no matching customer** (maybe deleted, or bad data).
- Customers `1` and `2` **match on both sides**.

This mismatch is exactly what makes join types matter — if everything matched perfectly, there'd be nothing to decide.

#### 1. Inner Join — "Only the Matches"

**Rule:** Keep only rows that exist in **both** tables.

```python
pd.merge(A, B, on="customer_id", how="inner")
```

| customer_id | name | product |
|---|---|---|
| 1 | Fedi | Laptop |
| 2 | Ahmed | Mouse |

- Eya (no order) → **dropped**.
- Order for customer 4 (no matching customer) → **dropped**.
- **Think of it as:** the overlap of a Venn diagram — only what's shared survives.

#### 2. Left Join — "Keep Everything from the Left, Fill Gaps with Blanks"

**Rule:** Keep **all rows from the left table** (Customers), whether or not they have a match. Unmatched columns from the right table get filled with `NaN` (empty).

```python
pd.merge(A, B, on="customer_id", how="left")
```

| customer_id | name | product |
|---|---|---|
| 1 | Fedi | Laptop |
| 2 | Ahmed | Mouse |
| 3 | Eya | NaN |

- Eya is **kept**, even though she has no order — `product` is just empty for her.
- Order for customer 4 → **dropped**, because 4 isn't in the left table.
- **Think of it as:** "the left table is the priority list — show everyone from it, order info or not."

#### 3. Right Join — "Keep Everything from the Right, Fill Gaps with Blanks"

**Rule:** The mirror image of left join — keep **all rows from the right table** (Orders) this time.

```python
pd.merge(A, B, on="customer_id", how="right")
```

| customer_id | name | product |
|---|---|---|
| 1 | Fedi | Laptop |
| 2 | Ahmed | Mouse |
| 4 | NaN | Keyboard |

- Order for customer 4 is **kept**, even with no matching customer — `name` is empty.
- Eya → **dropped**, since she isn't in the right table.
- **Think of it as:** left join, just flipped — now the right table is the priority list.

> **Simple trick to remember left vs. right:** whichever side you say "keep everything from" is the side that wins — the other side only shows up *if it has a match*.

#### 4. Full (Outer) Join — "Keep Absolutely Everything"

**Rule:** Keep **all rows from both tables**, matched or not. Fill any gaps with `NaN` on whichever side is missing.

```python
pd.merge(A, B, on="customer_id", how="outer")
```

| customer_id | name | product |
|---|---|---|
| 1 | Fedi | Laptop |
| 2 | Ahmed | Mouse |
| 3 | Eya | NaN |
| 4 | NaN | Keyboard |

- Nobody is dropped — every row from **both** tables appears.
- **Think of it as:** the union of the Venn diagram — everything, whether it matched or not.

#### Visual Summary

Imagine two overlapping circles (a Venn diagram): left circle = Customers, right circle = Orders, overlap = matches.

| Join Type | What You Get | Simple Analogy |
|---|---|---|
| **Inner** | Only the overlap | "Only show what's shared" |
| **Left** | Everything in the left circle (overlap + left-only) | "Priority to the left table" |
| **Right** | Everything in the right circle (overlap + right-only) | "Priority to the right table" |
| **Full (Outer)** | Both entire circles combined | "Show absolutely everything" |

#### One-line Memory Trick

- **Inner** = *strict* — must match on both sides.
- **Left** = *left table is boss* — always shown, matched or not.
- **Right** = *right table is boss* — always shown, matched or not.
- **Full/Outer** = *no one left behind* — everyone shown, matched or not.

#### Back to the Bootcamp Code

```python
merged_df = pd.merge(order_df, customer_df, on="customer_id", how="inner")
merged_df = pd.merge(merged_df, product_df, on="product_id", how="inner")
merged_df = pd.merge(merged_df, address_df, on="postal_code", how="left")
merged_df = pd.merge(merged_df, category_df, on="category", how="inner")
```

- The first two merges use `how="inner"` — meaning only orders with a **fully matching** customer_id/product_id are kept (safe, since every order should have a valid customer and product).
- The `address_df` merge uses `how="left"` — meaning **all orders are kept even if a postal_code has no matching address info** — a deliberate choice to avoid accidentally losing orders just because address data might be incomplete.
- This shows *why* the join type choice matters in practice, not just in theory: the goal is to avoid silently losing valid orders due to a missing lookup value.

---

### Applying Custom Functions — `.apply()`

```python
def categorize(sales):
  if sales < 300:
    return "Low"
  elif sales < 600:
    return "Medium"
  else:
    return "High"

df["category"] = df["sales"].apply(categorize)
```

- `.apply()` runs a function on **every value** in a column, one at a time, and returns the results as a new Series.
- Here, a custom function (`categorize`) classifies each sales value into "Low"/"Medium"/"High", and the result overwrites the `category` column.
- **Note:** unlike NumPy vectorization (which operates on the whole array using fast compiled code), `.apply()` still loops under the hood — it's more flexible (any custom logic allowed) but generally slower than a fully vectorized operation.

### Applying Functions — `lambda` (Anonymous Functions)

```python
# def div_two(sales):
#   return sales / 2

div_two = lambda sales: sales / 2
df["sales"] = df["sales"].apply(div_two)
```

- A **lambda** is a short, unnamed, one-line function — a quick alternative to writing a full `def` block for simple logic.
- `lambda sales: sales / 2` is equivalent to the commented-out `def div_two(sales): return sales / 2`, just more compact.
- Used here with `.apply()` to halve every value in the `sales` column.

### Unique Values & Mapping — `.unique()` and `.map()`

```python
df["segment"].unique()
```
- Returns all **distinct values** present in that column — useful for quickly checking categories before deciding how to handle them.
- Example output: `array(['Consumer', 'Corporate', 'Home Office'], dtype=object)`

```python
mapper = {
    'Consumer': 'A',
    'Corporate': 'B',
    'Home Office': 'C'
}

df["segment"] = df["segment"].map(mapper)
```

- `.map()` replaces each value in a column according to a dictionary — every `'Consumer'` becomes `'A'`, every `'Corporate'` becomes `'B'`, and so on.
- Common for **encoding categorical data** — converting text labels into shorter/simpler codes, a frequent preprocessing step before feeding data into ML models.

---

**Summary — what Pandas gives you:**

| Concept | Purpose |
|---|---|
| `DataFrame` / `Series` | Labeled 2D table / 1D column structures for real-world data |
| `read_csv` / `to_csv` | Load data from and save data to CSV files |
| `head`, `info`, `describe`, `columns` | Quickly inspect and understand a dataset |
| `to_datetime`, `.dt` accessor | Parse and extract parts of date/time data |
| `.iloc` / `.loc` | Select rows/columns by position or by label |
| Column selection (`df[[...]]`) | Build focused sub-tables from a larger dataset |
| Boolean masking (`df[mask]`) | Filter rows based on conditions |
| `merge()` + join types (inner/left/right/outer) | Join separate tables together, like an SQL join |
| `.apply()` / `lambda` | Apply custom logic to every value in a column |
| `.unique()` / `.map()` | Inspect and recode categorical values |

**Tying it back:** this is the direct, practical continuation of Sections 1–3 (Data) — Pandas is literally the tool used to load a real dataset (the Kaggle-style `train.csv`), inspect it, clean it, reshape it, filter it, and prepare it — all the "uses of data" discussed earlier, now hands-on.

---

*This concludes the Day 1 report: Data (Sections 1–3), Python Refresher (Section 4), NumPy (Section 5), and Pandas (Section 6).*
