# AI Fundamentals Bootcamp — Day 1: NumPy

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 13, 2026

---

## 5. NumPy

### What is NumPy?

- **NumPy** ("Numerical Python") is a library for working with **arrays** — grids of numbers — much faster and more memory-efficient than Python's built-in lists.
- It's the foundation almost every data/ML library (Pandas, scikit-learn, TensorFlow, PyTorch) is built on top of.
- Imported conventionally as:

```python
import numpy as np
```

### Why NumPy is Faster Than Lists

```python
# %timeit [x for x in range(10000)]
# %timeit np.arange(10000)
```

- `%timeit` is a Colab/Jupyter "magic command" that measures how long a piece of code takes to run.
- This comparison shows that building a list of 10,000 numbers with a Python list comprehension is **slower** than creating the same range with `np.arange()`.
- **Why:** Python lists store each item as a separate object with overhead (type info, memory pointers, etc.). NumPy arrays store data in one **contiguous block of memory**, all of the same type — so operations run in optimized, compiled C code instead of the Python interpreter loop.

### Creating Arrays — `np.arange()`

```python
x = np.arange(5, 100, 4)
```

- Similar to Python's `range()`, but returns a NumPy array instead of a range object.
- Syntax: `np.arange(start, stop, step)` → starts at 5, stops before 100, steps by 4.
- Output: `array([ 5,  9, 13, 17, ..., 97])`

```python
x.dtype
```

- `.dtype` tells you the **data type stored in the array** (e.g., `int64`). Every NumPy array holds a **single, uniform type** — this is a key difference from Python lists, which can mix types freely.
- Output example: `dtype('int64')`

```python
type(x)
```

- Confirms the *Python object type* itself — this returns `<class 'numpy.ndarray'>` (ndarray = "n-dimensional array"), NumPy's core data structure.

### Combining Arrays — `np.concatenate()`

```python
array_one = np.array([5, -2, 6, 0])
array_two = np.array([6, 11, 23, 43])
array = np.concatenate([array_one, array_two])
```

- `np.array()` converts a Python list into a NumPy array.
- `np.concatenate([...])` joins multiple arrays end-to-end into one.
- Output: `array([ 5, -2,  6,  0,  6, 11, 23, 43])`

### Creating Filled Arrays — `zeros`, `ones`, `full`

```python
np.zeros(10, dtype=np.int8)
```

- Creates an array of 10 zeros.
- `dtype=np.int8` forces the values to be stored as 8-bit integers (saves memory vs. default 64-bit) — useful when you know values will be small, since it reduces memory footprint.
- Output: `array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=int8)`

```python
np.ones(10, dtype=np.int16)
```

- Same idea, but filled with 1s, using 16-bit integers this time.

```python
ones = np.ones((3, 5))
```

- Passing a **tuple** `(3, 5)` creates a **2D array** — 3 rows, 5 columns, all filled with `1.0` (default type is `float64`).
- Useful attributes to know:

| Attribute | Meaning | Example Output |
|---|---|---|
| `type(ones)` | Python object type | `<class 'numpy.ndarray'>` |
| `ones.dtype` | Data type of elements | `dtype('float64')` |
| `ones.shape` | Dimensions (rows, cols) | `(3, 5)` |
| `ones.size` | Total number of elements | `15` |

### Reshaping Arrays

```python
np.arange(16).reshape((4, 4))
```

- Creates a flat array `[0, 1, 2, ..., 15]`, then `.reshape((4, 4))` rearranges it into a **4×4 grid** (matrix) — same data, different structure.
- **Key rule:** the total number of elements must match (`16 = 4 × 4`), or it throws an error.

```python
np.full((2, 5), 3.14).reshape(10)
```

- `np.full((2, 5), 3.14)` creates a 2×5 array filled entirely with `3.14`.
- `.reshape(10)` flattens it back into a 1D array of 10 elements.

```python
np.linspace(0, 1, 6)
```

- Creates **6 evenly spaced values between 0 and 1 (inclusive)**.
- Different from `arange` (which steps by a fixed increment) — `linspace` instead lets you fix *how many* points you want.
- Output: `array([0. , 0.2, 0.4, 0.6, 0.8, 1. ])`

### Indexing & Slicing

```python
x = np.arange(4, 20)
x[2]
```

- Same indexing logic as Python lists — `x[2]` grabs the 3rd element (0-indexed).

```python
x = x.reshape((4, 4))
x[1:3, 1:3]
```

- Once reshaped into a 2D grid, indexing takes **two parts**: `[row_slice, column_slice]`.
- `x[1:3, 1:3]` selects rows 1–2 and columns 1–2 → a smaller 2×2 sub-grid.

```python
y = np.arange(100).reshape((10, 10))
y[2:-2:2, 2:-2:2]
```

- Slicing supports a third value: **step**. Syntax is `[start:stop:step]`.
- `2:-2:2` means: start at index 2, stop 2 before the end, step by 2 — applied to both rows and columns.

### Boolean Masking — Filtering Arrays

```python
array = np.array([5, 11, -2, 0, 343, 77, 43, 15, -5, -7])
mask = np.array([True, False, False, True, True, True, False, True, False, True])

array[mask]
```

- A **mask** is an array of `True`/`False` values, same length as the original array.
- `array[mask]` returns only the elements where the mask is `True` — this is called **boolean indexing**, a core NumPy technique.
- Output: `array([  5,   0, 343,  77,  15,  -7])`

```python
array[array >= 0]
array[array < 0]
```

- You don't need to build the mask manually — comparing the array directly (`array >= 0`) creates the mask automatically, then filters in one step.
- `array[array >= 0]` → all non-negative values.
- `array[array < 0]` → all negative values.

```python
array[mask == False]
array[mask == True]
```

- Equivalent to filtering by the mask directly or its opposite — shown here just to demonstrate that masks are themselves regular boolean arrays you can compare/manipulate.

---

### Vectorization — "Do it to Everyone at Once, No Loop Needed"

**Beginner intuition:** imagine a classroom of students, and you want to give each one +5 bonus points.

**The "slow, manual" way (what you'd do with a Python list):**
```python
scores = [70, 80, 90]
new_scores = []
for score in scores:
    new_scores.append(score + 5)
# new_scores = [75, 85, 95]
```
You have to walk up to *each* student one at a time and add 5.

**The NumPy way (vectorized):**
```python
scores = np.array([70, 80, 90])
new_scores = scores + 5
# array([75, 85, 95])
```
You just shout "+5 to everyone!" across the whole room at once — no loop, no walking student to student. NumPy applies the operation to *every element simultaneously* internally (in fast compiled code), and hands back the full result.

**Vectorization = applying an operation to an entire array in one step, instead of looping element-by-element.**

From the code:
```python
theta = np.linspace(0, np.pi, 3)
np.sin(theta)
np.cos(theta)
```
- `np.pi` is NumPy's built-in constant for π.
- Instead of calculating `sin()`/`cos()` for each value in `theta` one at a time with a loop, NumPy calculates all of them at once — this is vectorization in action.

---

### Broadcasting & "Stretching" — What Happens When Shapes Don't Match

Vectorization is easy when both arrays are the *same size* (1-to-1 pairing). But what if they're **different sizes**? That's where broadcasting comes in.

**Beginner intuition:** you have 3 students, and you want to give a *single* bonus of +5 to all of them.

```python
scores = np.array([70, 80, 90])   # 3 students
bonus = 5                          # just one number
scores + bonus
# array([75, 85, 95])
```

You only gave *one* number (`5`), but NumPy automatically "stretched" it to apply to all 3 students, instead of complaining about a size mismatch.

**That stretching is called broadcasting** — NumPy's rule for automatically expanding a smaller array so it can match up with a bigger one, without manually copying it.

#### When Broadcasting Works vs. When It Fails

**✅ Works — shapes are compatible:**
```python
x1 = np.arange(12).reshape((4, 3))   # 4 rows, 3 columns
x2 = np.arange(4).reshape((4, 1))    # 4 rows, 1 column

x1 + x2
np.add(x1, x2)   # identical result, function form instead of the + operator
```
- `x2` has only **1 column**, but `x1` has **3 columns**.
- NumPy "stretches" that single column of `x2` and repeats it across all 3 columns to match `x1`'s shape — visually, as if `x2`'s one column were copy-pasted 3 times sideways — *then* the addition happens element by element.

**❌ Fails — shapes are incompatible:**
```python
array = np.array([5, 11, -2, 0, 343, 77, 43, 15, -5, -7])   # 10 elements
array + [5, 6]                                                # 2 elements
# ValueError: shapes (10,) (2,) could not be broadcast together
```
- NumPy can't figure out how to stretch a 2-element list to fit a 10-element array — 2 doesn't line up with 10 in a way NumPy allows.
- Compare this to the `+ 5` example: a **single number** (1 element) always broadcasts cleanly, because "repeat this one everywhere" is unambiguous. But "repeat these two values 5 times each? Or interleave them?" is ambiguous — so NumPy throws an error instead of guessing.

#### Simple Rule of Thumb

| Situation | Does it Broadcast? |
|---|---|
| Array + single number (scalar) | ✅ Always — the number stretches to every position |
| Array + smaller array whose shape "lines up" (e.g., one dimension is 1) | ✅ Yes — that dimension stretches |
| Array + array with a totally mismatched, non-1 size | ❌ No — ambiguous, throws an error |

#### Vectorization vs. Broadcasting — How They Relate

They are **not** the same thing — broadcasting supports vectorization, it isn't a synonym for it.

| Concept | What it is | Question it Answers |
|---|---|---|
| **Vectorization** | The *behavior*: applying an operation across a whole array in one step | "How do I avoid writing a loop?" |
| **Broadcasting / Stretching** | The *rule* that resizes mismatched shapes so vectorization can still happen | "What happens when the two arrays aren't the same size?" |

**Case 1 — Vectorization alone (same shapes, no stretching needed):**
```python
a = np.array([1, 2, 3])
b = np.array([10, 20, 30])
a + b
# array([11, 22, 33])
```
Same size, direct 1-to-1 pairing — vectorization only, nothing to broadcast.

**Case 2 — Vectorization *with* broadcasting (different shapes):**
```python
a = np.array([1, 2, 3])
a + 5
# array([6, 7, 8])
```
`5` isn't the same shape as `a`. Broadcasting kicks in first — stretching `5` into `[5, 5, 5]` — and only *then* does the vectorized addition happen.

> **The relationship in one line:** broadcasting happens **first** (if needed) to make shapes compatible → **then** vectorization performs the actual element-wise operation across the whole array at once. If shapes already match, vectorization happens with zero broadcasting needed.

---

**Summary — what NumPy gives you:**

| Concept | Purpose |
|---|---|
| `ndarray` | Fast, memory-efficient, uniformly-typed array structure |
| Creation functions (`arange`, `zeros`, `ones`, `full`, `linspace`) | Quickly generate arrays without manual loops |
| `reshape` | Restructure data into different dimensions |
| Indexing/Slicing | Access specific elements or sub-sections, including multi-dimensional |
| Boolean masking | Filter data based on conditions, without explicit loops |
| Vectorization | Apply operations across an entire array at once — fast and concise |
| Broadcasting | The rule that lets vectorization work even when array shapes differ |

This is the direct foundation for **Pandas**, which is essentially NumPy arrays with labels (row/column names) and extra tools for real-world tabular data — covered next.

---

*Next section (Pandas) to be added separately.*
