# AI Fundamentals Bootcamp — Day 2: Machine Learning Fundamentals (Theory)

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 14, 2026

---

## 9. Introduction to AI & Machine Learning

### 9.1 What is AI, in Simple Terms?

- **AI (Artificial Intelligence)** = the broad goal of making machines perform tasks that normally require human intelligence.
- In the simplest, practical terms: **AI exists to automate repetitive human tasks** — things humans do over and over, that a machine could instead handle faster and without fatigue.
- Classic AI achieved this by giving the machine **explicit algorithms** — step-by-step instructions for one specific task at a time.

### 9.2 The Birth of AI — The Turing Test

- AI as a field formally began being discussed in the 1950s, largely credited to **Alan Turing**.
- The **Turing Test**: a way to evaluate whether a machine can exhibit intelligent behavior indistinguishable from a human.
  - Setup: a human judge has a text conversation with both a human and a machine, without knowing which is which.
  - If the judge **cannot reliably tell which one is the machine**, the machine is said to have passed the test.
- This test didn't try to define *how* a machine thinks — it focused on **observable behavior**: if it acts convincingly human, that's the bar.

> **Modern note:** today's large language models are often informally discussed in relation to the Turing Test, since natural conversation is exactly what it measures — a real-world callback to a decades-old idea.

### 9.3 AI as "Search and Sort"

- A key idea emphasized by the instructor: **early/classic AI is fundamentally about searching and sorting** — this is why computer science education traditionally starts with searching and sorting algorithms.
- **Why:** almost every classic "intelligent" behavior — finding the shortest path, deciding the best next move in a game, retrieving the right piece of information — can be reframed as a **search problem**: searching through many possible options to find the best/correct one.
- **Sorting** matters because organized data can be searched far more efficiently (e.g., searching a sorted list is much faster than an unsorted one).

**AI's earliest practical role:** helping search for information as fast as possible — this is the root of things like early search engines, database lookups, and pathfinding systems.

### 9.4 Classic Search Algorithms

Three algorithms were introduced as concrete examples of "search" in action:

| Algorithm | Purpose | Where It's Used |
|---|---|---|
| **A\* (A-star)** | Finds the shortest/most efficient path between two points, using an estimate ("heuristic") to guide the search smartly instead of checking everything blindly | GPS navigation, pathfinding in games, robotics |
| **Minimax** | Decides the best possible move in a two-player game by simulating all future moves and assuming the opponent also plays optimally | Tic Tac Toe, Chess, and other turn-based strategy games |
| **Dijkstra's Algorithm** | Finds the shortest path from one point to all others in a network (graph), without needing a heuristic like A* | Network routing, maps, logistics |

**A\* vs. Dijkstra — quick distinction:** Dijkstra explores broadly and guarantees the shortest path to *everywhere*; A* uses a "smart guess" (heuristic) to search more directly toward *one specific* target, usually faster for that single goal.

**Minimax in simple terms:** imagine playing Tic Tac Toe — for every possible move you could make, the algorithm imagines *all* the ways the opponent could respond, then all the ways you'd respond after that, and so on, until the game ends. It then picks the move that leads to the **best guaranteed outcome for you**, assuming your opponent also plays their best.

**Visualization resources shared by the instructor:**
- A* pathfinding visualization: https://astar-visualisation.netlify.app/
- Minimax visualized with Tic Tac Toe: https://www.neverstopbuilding.com/blog/minimax
- Dijkstra's algorithm: https://www.davbyjan.com/

**Key takeaway:** *no single algorithm is universally "best"* — each one has trade-offs, and is suited to specific situations. Choosing the right algorithm depends on the problem's shape (do you need one shortest path, or all shortest paths? do you have a good heuristic or not? is it a competitive game?).

### 9.5 Rule-Based Systems

- Classic AI, including the algorithms above, generally falls under what's called a **rule-based system** — the machine follows a fixed, explicitly programmed set of rules/instructions to reach a decision.
- **Limitation:** every new task requires a human to sit down and manually write new rules/algorithms for it. There's no "learning" happening — the machine only does exactly what it's told, for exactly the situations it's told about.
- This limitation is exactly what motivated the shift toward **Machine Learning**.

### 9.6 From Classic AI to Machine Learning — The Human Brain Analogy

A simple, intuitive analogy explains *why* ML emerged:

- **Classic AI approach:** hard-code a rule for everything — e.g., manually programming the exact physics/logic of how to walk.
- **ML approach — inspired by how humans actually learn:**
  - A child isn't born knowing how to walk. They don't receive an explicit rulebook.
  - Instead, the child **observes** other people walking repeatedly (this observation phase = **training** in ML terms).
  - Over time, through repeated exposure and practice, the child becomes capable of walking themselves — without anyone writing out the exact rules of balance and motion.
  - Similarly: a child learns what foods taste like and what color they are simply by **experiencing** many examples over time — not by being handed a lookup table of "food X = red, tastes sweet."

**The core insight:** instead of manually programming rules for every possible task (classic AI), the goal shifts to **mimicking how the human brain learns** — by exposing a model to many examples (data) and letting it discover the patterns itself. This is the essence of Machine Learning.

| | Classic AI (Rule-Based) | Machine Learning |
|---|---|---|
| How it "knows" what to do | Explicit rules written by humans | Learns patterns from data (examples) |
| Needs new rules for new tasks? | Yes, manually, every time | No — retrain/adapt with new data |
| Analogy | A strict instruction manual | A child learning by observation & practice |

### 9.7 What is Machine Learning (ML)? What is Deep Learning (DL)?

- **Machine Learning (ML):** a subfield of AI where a system **learns patterns from data**, instead of following manually written rules, in order to make predictions or decisions on new, unseen data.
- **Deep Learning (DL):** a subfield **within** ML, based on **neural networks** — structures loosely inspired by how neurons in the human brain connect and interact. DL typically involves many layers of interconnected "neurons" (hence "deep"), and tends to excel at complex, high-dimensional data like images, audio, and text.

**Relationship (nested, not separate):**

```
Artificial Intelligence (AI)
   └── Machine Learning (ML)
          └── Deep Learning (DL)
```

| | Machine Learning | Deep Learning |
|---|---|---|
| Data needed | Can work with smaller datasets | Usually needs large amounts of data |
| Structure | Simpler models (e.g., decision trees, linear regression) | Neural networks with many layers |
| Feature handling | Often requires manual feature selection/engineering | Can automatically discover relevant features from raw data |
| Example | Predicting house prices from a spreadsheet of features | Recognizing objects in a photo |

> **Bootcamp scope note:** DL wasn't the focus of this bootcamp, but it's useful to know where it fits, since ML is often the stepping stone toward understanding DL later.

### 9.8 ML vs. BI vs. Data Analytics vs. Data Analysis — Clearing Up the Confusion

These terms often get mixed up. Here's a clear breakdown:

| Term | Focus | Goal | Example |
|---|---|---|---|
| **Data Analysis** | Examining data to understand what happened | Answer specific questions about *past* data | "Which product sold best last month?" |
| **Data Analytics** | Broader, often includes analysis + some prediction/statistics | Extract actionable insights, sometimes forward-looking | Sales trend analysis across quarters |
| **Business Intelligence (BI)** | Using dashboards/reports built on historical data to support business decisions | Help humans make decisions, using visualized data | A live dashboard tracking company KPIs |
| **Machine Learning (ML)** | Training a model to learn patterns and make predictions/decisions automatically | Automate prediction/decision-making, often on *new*, unseen data | Predicting whether a *new* customer will churn |

**The key distinguishing line:**
- **BI / Data Analytics / Data Analysis** = humans look at historical data to understand the past and make informed decisions themselves.
- **ML** = the machine itself learns from historical data and then makes predictions or decisions **automatically**, without a human manually deciding each time.

### 9.9 Types of Machine Learning

Machine learning approaches differ mainly based on **what kind of data you have**: labeled data, no labels, or an environment providing feedback.

```
                Types of Machine Learning
                        |
        ┌───────────────┼────────────────┐
        ↓                ↓                 ↓
  Unsupervised     Reinforcement       Supervised
   Learning          Learning           Learning
        |                                    |
 → Clustering                        → Classification
 → Dimension Reduction                → Regression
 → Associate Rule Learning
```

| Type | What It Means | Example Techniques |
|---|---|---|
| **Supervised Learning** | The data has **labeled answers** — the model learns from input-output pairs (e.g., house features → actual price) | Classification, Regression |
| **Unsupervised Learning** | The data has **no labels** — the model finds hidden patterns/structure on its own | Clustering, Dimension Reduction, Associate Rule Learning |
| **Reinforcement Learning** | The system learns through **interaction and feedback** (rewards/penalties) from an environment, rather than fixed data | Game-playing agents, robotics, self-driving decision systems |

**Quick definitions of the sub-techniques:**

- **Classification** (supervised): predicting a **category/label** (e.g., "spam" or "not spam").
- **Regression** (supervised): predicting a **continuous number** (e.g., predicting a house's price).
- **Clustering** (unsupervised): grouping similar data points together without predefined categories (e.g., grouping customers by similar behavior).
- **Dimension Reduction** (unsupervised): simplifying data by reducing the number of variables/features while preserving important information (useful for visualization or speeding up other models).
- **Associate Rule Learning** (unsupervised): discovering relationships between variables in large datasets (classic example: "customers who buy bread often also buy butter").

### 9.10 Reinforcement Learning — Real-World Example (Tesla)

- Mentioned as **outside the bootcamp's direct scope**, but useful as a real-world anchor:
- **Tesla's self-driving systems** are a commonly cited real-world reinforcement learning example — the system learns driving behavior through continuous interaction with the environment (road conditions, other vehicles, feedback from outcomes), gradually improving decision-making over time, rather than being explicitly told every possible driving rule.

### 9.11 Data Types in Machine Learning

Before choosing a model, it's necessary to understand the **type of data being worked with**, since this often determines which algorithms/approaches apply.

```
              Data Types in Machine Learning
                        |
        ┌───────────────┴────────────────┐
        ↓                                  ↓
  Numerical Data                    Categorical Data
  • Continuous values                • Discrete labels
  • Examples: Sales, Age, Profit     • Examples: Category, Region, Segment
        |                                  |
  Regression (Supervised)          Classification (Supervised)
   → Linear Regression              → Logistic Regression
                                     → Decision Trees
        |                                  |
  Clustering (Unsupervised)        Clustering (Unsupervised)
   → K-Means                        → K-Modes (or K-Means after encoding)
```

| Data Type | Description | Example Columns | Typically Used With |
|---|---|---|---|
| **Numerical Data** | Continuous, measurable values | Sales, Age, Profit | Regression (supervised), K-Means (unsupervised) |
| **Categorical Data** | Discrete labels/categories | Category, Region, Segment | Classification (supervised), K-Modes/encoded K-Means (unsupervised) |

**Simplified mapping:**

| Data Type | Supervised Task | Unsupervised Task |
|---|---|---|
| Numerical | Regression | Clustering (K-Means) |
| Categorical | Classification | Clustering (K-Modes, or K-Means after encoding) |

### 9.12 How to Pick the Right ML Approach

A practical decision-making shortcut, shared as a rule of thumb:

> **"For supervised learning: look at the type of the output. If it's a number → it's a regression (numerical) problem. If it's a category/label → it's a classification (categorical) problem. For unsupervised learning: the data must be numerical."**

**Step-by-step decision process:**

1. **Do you have labeled data (a known correct answer/output for each example)?**
   - **Yes** → Supervised Learning
   - **No** → Unsupervised Learning (data must generally be numerical, or converted/encoded into numerical form)

2. **If Supervised — what type is the output/target column?**
   - **Number** (e.g., price, age, sales) → **Regression**
   - **Category/Label** (e.g., "yes/no", "low/medium/high") → **Classification**

3. **If Unsupervised — what are you trying to do with the data?**
   - Find groups/similarities → **Clustering**
   - Simplify/reduce variables → **Dimension Reduction**
   - Find relationships between items → **Associate Rule Learning**

**Quick reference table:**

| Question | Answer | Approach |
|---|---|---|
| Do you have labeled outputs? | Yes | Supervised |
| Do you have labeled outputs? | No | Unsupervised |
| (Supervised) Output is a number? | Yes | Regression |
| (Supervised) Output is a category? | Yes | Classification |
| (Unsupervised) Data type? | Must be numerical | Clustering / Dimension Reduction / Associate Rules |

---

**Summary — what this section covers:**

| Concept | Purpose |
|---|---|
| Turing Test | Historical benchmark for machine intelligence |
| AI = Search & Sort | Foundational framing of classic AI problems |
| A*, Minimax, Dijkstra | Concrete classic search algorithms and their use cases |
| Rule-based systems | How classic AI worked, and its core limitation |
| Human learning analogy | Why ML emerged — learning from data vs. hard-coded rules |
| ML vs. DL | Where deep learning fits relative to ML |
| ML vs. BI/Analytics/Analysis | Distinguishing human-driven insight tools from automated learning |
| Types of ML | Supervised, Unsupervised, Reinforcement |
| Data types (numerical/categorical) | Determines which ML techniques apply |
| Decision trick | Practical shortcut for picking the right ML approach |

This section closes the theoretical loop before moving into hands-on coding with the dataset.

---

*Next: hands-on ML coding with a real dataset, to be added separately.*
