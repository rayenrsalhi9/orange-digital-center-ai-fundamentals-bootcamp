# AI Fundamentals Bootcamp — Day 1: Python Refresher

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 13, 2026

> This section is a refresher (not a from-scratch intro), covering the Python concepts revisited in the bootcamp before moving into NumPy and Pandas.

---

## 4.1 Python Fundamentals

### 1. First Look at Python

- Interpreted, high-level language — no compilation step, runs top to bottom.
- Dynamically typed — you don't declare variable types explicitly.
- Indentation-based blocks (no `{}`), which is why consistent spacing matters.

### 2. Variables — Storing Information

- A variable is a named reference to a value stored in memory.
- No `let`/`var`/`const` keywords — just assign directly.

```python
name = "Rayen"
age = 22
is_developer = True
```

### 3. Variables in Action

- Variables can be reassigned to different values (and even different types) at any time.
- Python resolves the type at runtime, not before.

```python
x = 10        # int
x = "ten"     # now a string, no error
```

### 4. Strings

- Text data type, enclosed in `'single'` or `"double"` quotes.
- Common operations: concatenation, slicing, length.

```python
first = "AI"
second = "Fundamentals"
combined = first + " " + second   # "AI Fundamentals"
print(len(combined))              # 17
print(combined[0:2])              # "AI"
```

### 5. String Formatting with f-Strings

- Cleanest way to inject variables/expressions into strings (Python 3.6+).

```python
name = "Rayen"
score = 95
print(f"{name} scored {score}%")          # Rayen scored 95%
print(f"Next year: {score + 5}")          # expressions work inline too
```

### 6. Capturing User Input

- `input()` always returns a **string**, even if the user types a number — conversion is needed for math.

```python
user_name = input("What's your name? ")
print(f"Hello, {user_name}!")
```

### 7. Basic Math — Arithmetic Operators

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `+` | Addition | `5 + 2` | `7` |
| `-` | Subtraction | `5 - 2` | `3` |
| `*` | Multiplication | `5 * 2` | `10` |
| `/` | Division (float result) | `5 / 2` | `2.5` |
| `//` | Floor division | `5 // 2` | `2` |
| `%` | Modulus (remainder) | `5 % 2` | `1` |
| `**` | Exponent | `5 ** 2` | `25` |

### 8. Type Checking and Type Conversion

- `type()` — check a variable's current type.
- Conversion functions: `int()`, `float()`, `str()`, `bool()`.

```python
age = "22"
print(type(age))        # <class 'str'>

age = int(age)           # convert to int
print(type(age))        # <class 'int'>

height = float("1.75")   # "1.75" -> 1.75
```

> **Why this matters for data/AI work:** every dataset value loaded later (from a CSV, user input, or API) often arrives as text/mixed types — type checking and conversion is the first thing done before running any calculation on it. This directly connects to Pandas' `dtype` handling covered later.

---

## 4.2 Python Logic & Loops

### 1. Intro

- This section is about controlling *flow* — making decisions and repeating actions, plus grouping data with lists/tuples.

### 2. Lists

- Ordered, mutable (changeable) collections — can hold mixed types.

```python
fruits = ["apple", "banana", "cherry"]
print(fruits[0])        # "apple"
fruits[1] = "mango"      # lists are mutable
print(fruits)             # ["apple", "mango", "cherry"]
```

### 3. List Functions

| Function/Method | Purpose | Example |
|---|---|---|
| `len(list)` | Count items | `len(fruits)` → `3` |
| `.append(x)` | Add item to end | `fruits.append("kiwi")` |
| `.remove(x)` | Remove specific item | `fruits.remove("banana")` |
| `.sort()` | Sort in place | `fruits.sort()` |
| `sorted(list)` | Return new sorted list | `sorted(fruits)` |
| `.pop()` | Remove & return last item | `fruits.pop()` |

### 4. `random` Module

- Used to generate randomness — picking random items, shuffling, random numbers.

```python
import random

fruits = ["apple", "banana", "cherry"]
print(random.choice(fruits))     # random single item
random.shuffle(fruits)           # shuffles list in place
print(random.randint(1, 10))     # random int between 1-10 inclusive
```

### 5. `join`

- Combines a list of strings into one string, with a separator.

```python
words = ["AI", "is", "powerful"]
sentence = " ".join(words)
print(sentence)   # "AI is powerful"
```

### 6. Equality Operator (`==`)

- Checks if two values are *equal* (not the same as assignment `=`).

```python
a = 5
b = 5
print(a == b)   # True
```

### 7. Comparison Operators

| Operator | Meaning |
|---|---|
| `==` | Equal to |
| `!=` | Not equal to |
| `>` | Greater than |
| `<` | Less than |
| `>=` | Greater than or equal |
| `<=` | Less than or equal |

### 8. if-else

```python
age = 20
if age >= 18:
    print("Adult")
else:
    print("Minor")
```

### 9. if-elif-else

```python
score = 75
if score >= 90:
    print("A")
elif score >= 70:
    print("B")
else:
    print("C")
```

### 10. String Methods

| Method | Purpose | Example |
|---|---|---|
| `.upper()` | Convert to uppercase | `"hi".upper()` → `"HI"` |
| `.lower()` | Convert to lowercase | `"HI".lower()` → `"hi"` |
| `.strip()` | Remove leading/trailing whitespace | `" hi ".strip()` → `"hi"` |
| `.replace(a,b)` | Replace substring | `"hi".replace("h","H")` → `"Hi"` |
| `.split()` | Split string into list | `"a,b,c".split(",")` → `["a","b","c"]` |

### 11. Tuples

- Like lists, but **immutable** (cannot be changed after creation). Used when data shouldn't change.

```python
coordinates = (10, 20)
# coordinates[0] = 5   # this would raise an error
```

### 12. While Loops

- Repeats as long as a condition is `True`.

```python
count = 0
while count < 3:
    print(count)
    count += 1
```

### 13. `.append()`

- Adds an item to the end of a list (used heavily inside loops to build up data).

```python
numbers = []
for i in range(5):
    numbers.append(i * 2)
print(numbers)   # [0, 2, 4, 6, 8]
```

### 14. Exercise: Avoid Repeated Words

- A classic combined exercise: iterate through a list of words, and only add to a new list if it's not already there (uses loop + `if` + `append`).

```python
words = ["ai", "data", "ai", "python", "data", "model"]
unique_words = []

for word in words:
    if word not in unique_words:
        unique_words.append(word)

print(unique_words)   # ["ai", "data", "python", "model"]
```

> **Why this matters for data/AI work:** loops + conditionals + lists are exactly how you'll later iterate over rows/columns before learning Pandas' vectorized shortcuts. Understanding the "manual" way first makes it clear *why* NumPy/Pandas are faster and more convenient.

---

## 4.3 Python Functions and Error Handling

### 1. Intro

- This section shifts from "writing instructions line by line" to organizing code into **reusable blocks** (functions), and handling things that go wrong gracefully (error handling).

### 2. Functions

- A function is a named, reusable block of code that performs a task.

```python
def greet():
    print("Hello!")

greet()   # calling the function
```

### 3. Function Parameters

- Parameters let you pass data *into* a function so it can work with different inputs.

```python
def greet(name):
    print(f"Hello, {name}!")

greet("Rayen")   # Hello, Rayen!
greet("Ali")     # Hello, Ali!
```

- You can also set **default parameter values**:

```python
def greet(name="Guest"):
    print(f"Hello, {name}!")

greet()          # Hello, Guest!
```

### 4. Return Values

- Functions can send a value back to wherever they were called, using `return`.
- Difference from `print()`: `print` just displays; `return` gives the value back so it can be stored/reused.

```python
def add(a, b):
    return a + b

result = add(3, 5)
print(result)   # 8
```

### 5. For Loops

- Iterates over a sequence (list, string, range, etc.) — a cleaner alternative to `while` when you know what you're looping over.

```python
for i in range(5):
    print(i)          # 0 1 2 3 4

fruits = ["apple", "banana", "cherry"]
for fruit in fruits:
    print(fruit)
```

### 6. Display the Queue / Call Next

- A practice pattern simulating a **queue system** (e.g., customer service line, printer queue), combining lists + functions.

```python
queue = ["Client A", "Client B", "Client C"]

def display_queue():
    print("Current queue:", queue)

def call_next():
    if queue:
        next_person = queue.pop(0)
        print(f"Now serving: {next_person}")
    else:
        print("Queue is empty.")

display_queue()
call_next()        # Now serving: Client A
display_queue()
```

> *(Placeholder — to be replaced/adjusted with the exact logic once the bootcamp `.py` files are reviewed.)*

### 7. Logical Operators

| Operator | Meaning | Example |
|---|---|---|
| `and` | True if both conditions are true | `age > 18 and has_id` |
| `or` | True if at least one condition is true | `is_admin or is_owner` |
| `not` | Reverses a boolean | `not is_banned` |

```python
age = 20
has_id = True
if age >= 18 and has_id:
    print("Entry allowed")
```

### 8. Guard Clauses

- Early `return`/`exit` checks placed at the top of a function to handle invalid cases first — keeps the main logic clean and avoids deep nesting.

```python
def divide(a, b):
    if b == 0:
        print("Cannot divide by zero.")
        return None      # guard clause
    return a / b
```

### 9. Guard Against Crashes and Bad Output

- Extending guard clauses to validate inputs *before* they cause runtime errors or silently wrong results.

```python
def get_average(numbers):
    if not numbers:              # guard: empty list
        print("List is empty.")
        return None
    return sum(numbers) / len(numbers)
```

### 10. try / except

- Catches errors at runtime instead of letting the program crash.

```python
try:
    value = int(input("Enter a number: "))
    print(10 / value)
except ValueError:
    print("That's not a valid number.")
except ZeroDivisionError:
    print("Cannot divide by zero.")
```

### 11. Validate User Input

- Combines everything above: loop + try/except + guard clauses, to keep asking until valid input is given.

```python
def get_valid_number():
    while True:
        try:
            num = int(input("Enter a whole number: "))
            return num
        except ValueError:
            print("Invalid input, try again.")

age = get_valid_number()
print(f"You entered: {age}")
```

> **Why this matters for data/AI work:** real datasets are messy — missing values, wrong types, unexpected input. Guard clauses and `try/except` are exactly the mindset needed before/while cleaning data with Pandas (e.g., handling `NaN`, bad rows, malformed CSV entries) — the "defensive programming" foundation for that.

---

## 4.4 Bonus: Concepts Worth Knowing Before NumPy/Pandas

### 1. Dictionaries (`dict`)

- Key-value pairs — used constantly for structured/labeled data.

```python
student = {"name": "Rayen", "age": 22, "field": "Software Development"}
print(student["name"])     # Rayen
student["age"] = 23        # update value
```

### 2. List Comprehensions

- A concise one-line way to build a list, often replacing a `for` + `append` pattern.

```python
# Traditional way
squares = []
for x in range(5):
    squares.append(x ** 2)

# List comprehension way
squares = [x ** 2 for x in range(5)]
print(squares)   # [0, 1, 4, 9, 16]
```

### 3. Importing Modules/Libraries

- How external functionality is brought in — this is the literal bridge to NumPy/Pandas.

```python
import numpy as np
import pandas as pd
```

### 4. Basic File Handling

- Reading data from a file — relevant since Pandas' `read_csv()` is really just a smarter, built-in version of this.

```python
with open("data.txt", "r") as file:
    content = file.read()
    print(content)
```

---

*Next section (NumPy & Pandas, based on the bootcamp's `.py` files) to be added separately.*
