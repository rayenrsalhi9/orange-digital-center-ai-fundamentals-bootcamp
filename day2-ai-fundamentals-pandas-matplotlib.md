# AI Fundamentals Bootcamp — Day 2: Pandas Follow-up & Matplotlib

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 14, 2026

---

## 7. Pandas Follow-up — Aggregation, Grouping & String Cleaning

### Quick Column Statistics

```python
df["sales"].mean()
df["sales"].count()
df["sales"].min()
df["sales"].max()
```

- These are **aggregate functions** — they take an entire column (Series) and collapse it into a **single summary value**.

| Method | Returns |
|---|---|
| `.mean()` | Average of all values |
| `.count()` | Number of non-null values |
| `.min()` | Smallest value |
| `.max()` | Largest value |

- Note: `.count()` counts **non-missing** values only — if some rows have `NaN` in that column, they're excluded. This is different from `len(df)`, which counts *all* rows regardless of missing data.

---

### Grouping Data — `.groupby()`

**The idea:** instead of calculating a statistic on the *whole* column at once, you want to calculate it **separately for each category** (e.g., total sales *per region*, not just total sales overall).

**Beginner analogy:** imagine sorting a pile of receipts into separate envelopes — one envelope per store region. Once sorted, you can total up each envelope separately instead of one giant pile.

```python
df.groupby("order_year")["order_id"].count()
```

- `df.groupby("order_year")` splits the DataFrame into groups — one group per unique year.
- `["order_id"]` picks which column to summarize within each group.
- `.count()` counts how many order_ids exist per year.
- **Result:** a Series showing "number of orders" per year.

```python
df.groupby("segment")["sales"].sum()
```

- Same pattern: group by `segment` (e.g., Consumer/Corporate/Home Office), then sum up `sales` **within each group**.
- **Result:** total sales per segment.

**General pattern to remember:**
```python
df.groupby("column_to_group_by")["column_to_summarize"].some_function()
```

---

### Multiple Aggregations at Once — `.agg()`

```python
df.groupby("segment")["sales"].agg(["sum", "mean", "max"])
```

- Instead of running `.sum()`, `.mean()`, `.max()` as three separate lines, `.agg([...])` runs **multiple aggregation functions in one call**, returning a table with one column per statistic.
- Output looks like:

| segment | sum | mean | max |
|---|---|---|---|
| Consumer | ... | ... | ... |
| Corporate | ... | ... | ... |
| Home Office | ... | ... | ... |

---

### Custom Aggregation with `lambda`

```python
df.groupby("region")["sales"].agg(lambda x: x.max() - x.min())
```

- `.agg()` also accepts a **custom function** (here, a lambda) instead of a built-in name like `"sum"`.
- Inside the lambda, `x` represents **all the sales values within one group** (one region at a time).
- `x.max() - x.min()` calculates the **range** (spread between highest and lowest sale) for each region.
- This is the flexible version of `.agg()` — use built-in strings for common stats, or a lambda when custom logic is needed.

---

### Counting Unique Values

```python
print("customers count", df["customer_id"].count())
print("unique customers count", len(df["customer_id"].unique()))
```

- `.count()` → total number of customer_id entries (including duplicates — e.g., a customer with 5 orders counts 5 times).
- `.unique()` → returns only the **distinct** customer_ids (no duplicates), and `len(...)` counts how many there are.
- **Difference in plain terms:** "how many orders were placed" vs. "how many actual different customers placed them."

---

### Grouping by Multiple Columns

```python
customers_ranking_df = df.groupby(["customer_id", "customer_name"])["sales"].sum().reset_index()
```

- Grouping can use **more than one column** by passing a list — here, grouping by both `customer_id` and `customer_name` together (since they always pair up 1-to-1, this keeps the name attached to the result).
- `.sum()` totals sales per customer.
- `.reset_index()` — important detail: after a `groupby`, the grouped columns become the **index** of the result, not regular columns. `.reset_index()` converts them back into normal columns, turning the result into a clean, flat DataFrame again — much easier to work with (sort, filter, export).

```python
customers_ranking_df.sort_values("sales", ascending=False, inplace=True)
```

- `.sort_values("sales", ascending=False)` sorts the DataFrame by the `sales` column, **highest to lowest**.
- `inplace=True` applies the sort directly to `customers_ranking_df`, without needing to reassign it.

```python
top_three_customers = customers_ranking_df.iloc[:3]
```

- After sorting, `.iloc[:3]` grabs the **first 3 rows by position** — i.e., the top 3 customers by total sales.

```python
customers_ranking_df
top_three_customers
```

- Simply displaying both DataFrames — the full ranked list, and the top-3 subset.

---

### Grouping by Multiple Columns — Two-Level Breakdown

```python
df.groupby(["region", "order_year"])["sales"].sum()
```

- Groups by **two columns at once** — creates a breakdown of total sales **per region, per year** (a combination of both).
- Result has a **MultiIndex** (two levels of row labels: region, then year) — more compact, but slightly harder to read/filter directly.

```python
df.groupby(["region", "order_year"])["sales"].sum().reset_index()
```

- Same result, but `.reset_index()` flattens the two-level grouping back into regular columns — `region`, `order_year`, and `sales` as three separate flat columns, easier to read or export.

---

### Sorting a Sliced Column

```python
df.loc[:5, "customer_name"].sort_values()
```

- `df.loc[:5, "customer_name"]` selects the `customer_name` column, for rows with label up to and including `5` (recall from Day 1: `.loc` includes the end of the range).
- `.sort_values()` sorts those selected names **alphabetically**.

---

### Cleaning Text Data — String Methods with `.str`

```python
customer_names = df["customer_name"].str.lower()
```

- `.str` is a special accessor (similar to `.dt` for dates) that unlocks **string methods** applied to every value in the column at once — no loop needed.
- `.str.lower()` converts every customer name to lowercase.

```python
customer_names = customer_names.str.replace(" ", "_")
```

- `.str.replace(" ", "_")` replaces every space with an underscore across all names — e.g., `"john smith"` → `"john_smith"`.

```python
df["customer_name"] = customer_names.str.replace("'", "")
```

- Another `.str.replace()` call, this time removing apostrophes entirely (e.g., `"o'brien"` → `"obrien"`).
- The final cleaned result is assigned back into `df["customer_name"]`, overwriting the original column.

> **Why this matters:** this is a classic **data cleaning** step — standardizing text (lowercase, no spaces, no special characters) is common before using values as identifiers, keys, filenames, or categorical inputs for ML models, where consistency matters (`"John Smith"` and `"john smith"` should usually be treated as the same value).

---

**Summary — what this section adds:**

| Concept | Purpose |
|---|---|
| `.mean()`, `.count()`, `.min()`, `.max()` | Quick single-value statistics on a column |
| `.groupby()` | Split data into categories, then summarize each separately |
| `.agg([...])` | Run multiple aggregations at once |
| `.agg(lambda ...)` | Run custom aggregation logic per group |
| `.unique()` + `len()` | Count distinct values vs. total values |
| `.reset_index()` | Flatten grouped results back into regular columns |
| `.sort_values()` | Order rows by a column's values |
| `.str` accessor | Apply string cleaning methods across an entire column at once |

This section builds directly on the masking/filtering concepts from Day 1, and introduces the analytical side of Pandas — turning raw rows into **insights** (rankings, totals, breakdowns), tying back to Section 3's "Uses of Data" (specifically decision-making and research/insights).

---

## 8. Matplotlib — Visualizing Data

### What is Matplotlib?

- **Matplotlib** is Python's foundational plotting library — it turns numbers into visuals (line charts, bar charts, histograms, pie charts, etc.).
- Pandas' `.plot()` method (used since Day 1 with `df["Sales"].plot()`) actually runs on top of Matplotlib behind the scenes — Pandas just gives a shortcut, but Matplotlib is what actually draws and controls the chart.
- Imported conventionally as:

```python
import matplotlib.pyplot as plt
```

- `plt` is the standard alias — nearly all Matplotlib code uses this exact shorthand.

---

### Basic Line Plot

```python
df["sales"].plot()
plt.title("Sales evolution")
plt.xlabel("Order ID")
plt.ylabel("Sales")
plt.show()
```

- `df["sales"].plot()` draws a **line chart** of the `sales` column — by default, one point per row, connected in order (the row's position becomes the x-axis).
- `plt.title(...)` adds a title above the chart.
- `plt.xlabel(...)` / `plt.ylabel(...)` label the horizontal and vertical axes — important so the chart is understandable without guessing what the numbers represent.
- `plt.show()` actually **renders/displays** the chart. Without this call, in some environments the plot might not appear, since Matplotlib builds the chart in memory first, then needs to be told to display it.

> **Simple mental model:** Pandas draws the raw shape (`.plot()`), Matplotlib's `plt` functions are then used to **decorate and finalize** it (titles, labels, then display).

---

### Combining `.groupby()` with `.plot()`

```python
df.groupby("region")["sales"].sum().plot()
plt.title("Sales per region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.show()
```

- This is a direct continuation of the grouping concepts above: `df.groupby("region")["sales"].sum()` produces a Series (total sales per region).
- Calling `.plot()` directly on that Series immediately visualizes it — no need to convert anything, since `.plot()` works on both DataFrames and Series.
- Same labeling pattern as before: title, x-label, y-label, then `plt.show()`.
- **Key insight:** any Series or DataFrame produced by `groupby`/aggregation can be piped straight into `.plot()` — this is why grouping and plotting fit together so naturally.

```python
df.groupby("order_year")["sales"].sum().plot()
plt.show()
```

- Same pattern, but grouped by `order_year` instead — shows sales trend **across years** as a line chart.
- Notice this example skips the title/label calls — they're optional; without them, Matplotlib just uses default (blank) labels.

---

### Different Chart Types — the `kind` Parameter

By default, `.plot()` draws a **line chart**. The `kind` parameter switches to other chart types.

```python
df.groupby("region")["sales"].sum().plot(kind="hist")
```

- `kind="hist"` draws a **histogram** — a chart showing the **distribution/frequency** of values (how many fall into different value ranges/"bins"), rather than plotting each value individually in sequence.
- Note: for this specific data (total sales per region, only a handful of regions), a histogram is a slightly unusual choice — histograms are more meaningful with **many** data points spread across a range, to see the overall shape of the distribution (e.g., are most sales values clustered low, or spread out evenly?).

```python
df.groupby("region")["sales"].sum().plot(kind="pie", autopct="%1.1f%%")
plt.title("Sales grouping per region")
plt.show()
```

- `kind="pie"` draws a **pie chart** — shows each region's sales as a **slice/proportion of the whole**, ideal for comparing "share of total" rather than exact values.
- `autopct="%1.1f%%"` formats the percentage labels shown on each slice:
  - `%1.1f` → a floating-point number with 1 digit before and 1 digit after the decimal point (e.g., `23.4`)
  - `%%` → a literal `%` symbol (needs to be doubled because `%` is a special formatting character)
  - Combined: each slice is labeled like `23.4%`.

---

### Choosing the Right Chart Type — Quick Reference

| `kind` | Best For | Example Use Case Here |
|---|---|---|
| `line` (default) | Trends over a sequence/time | Sales evolution across orders or years |
| `hist` | Distribution/frequency of values | Spread of sales values across many rows |
| `pie` | Proportion of a whole | Each region's share of total sales |
| `bar` *(not used here, but common)* | Comparing distinct categories side-by-side | Sales per region, side-by-side bars |

> **Note worth flagging:** for comparing sales *per region* specifically, a **bar chart** (`kind="bar"`) is often clearer than a line chart, since regions are separate categories, not a continuous sequence — line charts imply a progression/order that doesn't really exist between "East," "West," "North," etc. Worth keeping in mind as a tip, even though the bootcamp code used the default line chart for that case.

---

**Summary — what Matplotlib gives you:**

| Concept | Purpose |
|---|---|
| `import matplotlib.pyplot as plt` | Standard way to bring in plotting functionality |
| `.plot()` (via Pandas) | Quickly visualize a Series/DataFrame without manual chart-building |
| `plt.title()`, `plt.xlabel()`, `plt.ylabel()` | Label and describe the chart |
| `plt.show()` | Render/display the final chart |
| `kind="line"/"hist"/"pie"/"bar"` | Switch between chart types depending on what's being shown |

**Tying it back:** this closes the loop from Day 1's Data theory → this section's analysis (`groupby`, aggregation) → now **visualization**, turning grouped numbers into charts that are far easier to interpret at a glance than raw tables — a natural stepping stone before diving into actual ML modeling next.

---

*Next: Day 2 continues into Machine Learning concepts, to be added separately.*
