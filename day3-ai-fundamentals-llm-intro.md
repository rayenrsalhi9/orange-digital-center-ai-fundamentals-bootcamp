# AI Fundamentals Bootcamp — Day 3: Introduction to LLMs (Part 1 — Theory)

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 15, 2026

---

## 17. Introduction to LLMs

### 17.1 What is an LLM? What is NLP?

- **NLP (Natural Language Processing)** is the broader field of AI focused on enabling computers to **understand, interpret, and generate human language** — text or speech. It existed long before LLMs, covering things like spam filters, translation tools, and voice assistants.
- **LLM (Large Language Model)** is a specific, modern type of NLP system — a model trained on enormous amounts of text, capable of understanding and generating human-like language.

**The core definition:**

> *"A Language Model is a computational model that predicts sequences in natural language."*

- **In plain terms:** an LLM's fundamental job is incredibly simple to state, even though the internal mechanics are complex — **given some text, predict what word (or piece of word) comes next.**
- **Input:** a natural language sequence (e.g., "The sun rises in the")
- **Output:** a **probability distribution** over possible next tokens — not a single guaranteed answer, but a ranked list of likely next pieces of text, each with a confidence score.

**Worked example:**

Input: *"The sun rises in the"*

| Predicted next word | Probability |
|---|---|
| east | 0.68 |
| morning | 0.20 |
| west | 0.07 |
| sky | 0.03 |
| city | 0.02 |

- The model doesn't "know" the answer is "east" the way a person does — it calculates that, based on everything it learned from massive amounts of text, "east" is the **most statistically likely** continuation (68% confidence here), so it picks that as its prediction.
- **This single mechanism — predict the next token, one at a time — is the entire foundation LLMs are built on.** Long, coherent paragraphs of AI-generated text are produced by repeating this "predict the next piece" process over and over, each new prediction added to the growing sequence and fed back in as new input.

**Another example, same mechanism, different sentence:**

Input: *"The weather today is"* → Output: *"...sunny and beautiful."*

| Predicted next word | Probability |
|---|---|
| sunny | 0.68 |
| rainy | 0.18 |
| cloudy | 0.09 |
| windy | 0.05 |

**The three-step summary:**
1. **Understands** natural language (the input)
2. **Learns patterns** from data (during training)
3. **Predicts** the next part of the sequence (the output)

### 17.2 Interface vs. Model — A Critical Distinction

A genuinely common point of confusion, worth being very precise about:

> **ChatGPT is an interface (a website/app) — not an LLM itself.**

**Breaking down the layers:**

| Layer | OpenAI Example | Anthropic Example | What It Is |
|---|---|---|---|
| **The Model** | GPT (e.g., GPT-4, GPT-5) | Claude (e.g., Claude Sonnet, Claude Haiku, Claude Fable) | The actual trained LLM — the "brain" that does the predicting |
| **The Interface/Software** | ChatGPT | Claude.ai, Claude Code | The website/app/tool people use to *access and interact with* the model |

- **GPT** is the actual **model** — the neural network trained to predict text.
- **ChatGPT** is the **product/interface** built *around* GPT — the chat website, with a UI, conversation history, buttons, etc. A user is never talking to "raw GPT" directly through ChatGPT; they're talking to it *through* an interface that sends messages to the model and displays its responses.
- **Same structure applies to Claude:** Claude Sonnet, Claude Haiku, and Claude Fable are **models** — different underlying LLMs with different capabilities/sizes. Claude.ai (the chat website) and Claude Code (a coding tool) are **software products/interfaces** that let people access those models.

**Why this distinction matters:** the same underlying model can power *many different interfaces* — an LLM model can be embedded into a chat app, a coding tool, a customer service bot, or an API used by developers to build their own products entirely. The **model** is the reusable engine; the **interface** is just one specific way of putting that engine in front of a user.

### 17.3 An LLM is a Machine Learning Model

- Directly connecting back to the Day 2 ML theory section: **an LLM is, fundamentally, a type of Machine Learning model** — specifically, a very large one, trained using **Deep Learning**, on enormous amounts of text data.
- It follows the exact same core ML principle covered throughout this report: rather than being hard-coded with grammar rules or facts, an LLM **learns patterns from data** (billions of sentences, books, articles, code, conversations) during a training process, and uses those learned patterns to generate new text.

### 17.4 Why "Large" in "Large Language Model"?

> *"'Large' refers to the enormous scale of the model. More parameters = greater capacity to learn complex patterns and knowledge."*

**What is a "parameter"?**

- A **parameter** is one of the many internal, adjustable numeric values inside a neural network that get fine-tuned during training — think of them as the tiny "knobs" the model adjusts as it learns from data. A model with more parameters has more of these adjustable knobs, giving it more capacity to represent complex, nuanced patterns.

**Model size scale:**

| Size Category | Approximate Parameter Count |
|---|---|
| Small | ~10M (10 million) |
| Medium | ~100M (100 million) |
| Large | ~1B (1 billion) |
| Very Large | ~10B (10 billion) |
| Huge | ~100B+ (100+ billion) |

- **The general relationship:** more parameters → more capacity to learn complex relationships and represent broader knowledge → generally more capable models, though this comes at the cost of needing far more data and computing power to train.
- This is why modern LLMs (GPT, Claude, etc.) are called "Large" — they sit at the very upper end of this scale, with parameter counts in the tens or hundreds of billions (or more).

### 17.5 The Transformer Architecture

- **The Transformer** is the specific type of neural network architecture (design/blueprint) that modern LLMs are built on. It was introduced by researchers in 2017 and became the foundation nearly all major LLMs use today (GPT, Claude, and others).
- **What makes it special, in the simplest possible terms:** Transformers are especially good at understanding **relationships between words in a sequence, no matter how far apart they are** — using a mechanism called **"attention"**, which lets the model weigh how relevant every other word in the input is to understanding the current word being processed.

**Beginner analogy:** imagine reading the sentence *"The trophy didn't fit in the suitcase because it was too big."* — to understand what "it" refers to (the trophy, not the suitcase), a reader's brain automatically "pays attention" back to the relevant earlier word. The Transformer's attention mechanism does something conceptually similar — letting the model figure out which words in a sentence matter most to each other, regardless of their distance apart in the text.

> **Note:** "more transformers = more accuracy" is best understood as **"more transformer layers/blocks (and more parameters) generally means more capacity to learn complex patterns"** — this connects directly to Section 17.4's parameter-count discussion; it's less about literally counting "transformers" as separate units, and more about the overall scale/depth of the transformer-based network.

> **Scope note:** the full technical details of *how* the Transformer/attention mechanism works internally is a deep, advanced topic — likely to be explored further later in the bootcamp or in dedicated deep learning material. For now, the key takeaway is: **Transformer = the architecture (blueprint) that lets LLMs understand context and relationships between words effectively, which is what allows them to generate coherent, relevant text.**

### 17.6 From Text to Tokens — Tokenization

**The problem:** an LLM's internal math can't work directly on raw text — words and letters aren't numbers. Before any processing can happen, text has to be broken down and converted into a form the model can actually work with. **Tokenization is the first step of this conversion.**

> *"Breaking a sentence into tokens (the building blocks a model reads)."*

**Worked example:**

Input Text: *"The sun rises in the"*

| Token | Position |
|---|---|
| The | 1 |
| sun | 2 |
| rises | 3 |
| in | 4 |
| the | 5 |

- A **token** is a chunk of text — often a whole word, but sometimes just part of a word (especially for longer, less common, or made-up words), or even punctuation.
- **Each token is a unit the model uses to process and predict the next token** — this is exactly the mechanism described in Section 17.1 (predicting one next piece at a time); "next piece" specifically means "next token."

**A more detailed view — each token also gets a numeric Token ID:**

| Token | Token ID |
|---|---|
| The | 464 |
| sun | 1507 |
| rises | 19114 |
| in | 287 |
| the | 279 |
| \<\|endoftext\|\> | 50256 |

- Every unique token a model knows about has a fixed numeric ID, from a predefined **vocabulary** (the complete set of tokens the model was trained to recognize).
- `<|endoftext|>` is a special **control token** — not a real word, but a marker the model uses to represent "the end of this piece of text," helping it understand where one document/message ends.

**Why tokenization matters:** it's the essential bridge between human-readable language and the pure numbers a neural network can actually compute with. Nothing else in the model — no prediction, no attention, no learning — can happen until text is broken into tokens and assigned these IDs.

### 17.7 From Tokens to Vectors — Embeddings

**The problem, one level deeper:** a Token ID (like `1507` for "sun") is just an arbitrary number — it doesn't capture *meaning*. The model needs a way to represent each token that reflects what it actually **means**, and how it **relates** to other tokens. This is what **embeddings** solve.

> *"Embeddings are numerical representations of real-world data (text, images, audio...)"*
> *"Embeddings convert tokens (discrete symbols) into dense vectors (continuous numbers) that encode semantic meaning."*

**Step-by-step pipeline:**

1. **Input Text** — the raw sentence: *"The sun rises in the"*
2. **Tokenization** — split into tokens and Token IDs (Section 17.6)
3. **Embedding Lookup** — each Token ID is used to look up a corresponding row in an **Embedding Matrix** (a giant table: one row per possible token in the vocabulary, one column per "embedding dimension")
4. **Vectors (Embeddings)** — the result: each token is now represented as a **list of numbers** (a vector) — in the simplified example, 8 numbers per token (`dimension = 8`), e.g.:

   | Token | Embedding Vector (example) |
   |---|---|
   | The | 0.21, -0.17, 0.33, 0.02, -0.11, 0.07, 0.45, -0.31 |
   | sun | 0.62, 0.34, -0.25, 0.11, -0.37, 0.48, 0.19, -0.16 |

5. **Usage** — these vectors are what the model actually uses internally — fed into the attention mechanism (Section 17.5) and used to make predictions.

**What is a "vector" here, in the simplest possible terms?**

- A **vector** is just a **list of numbers** representing a point in space — similar in spirit to coordinates like `(x, y)` on a 2D graph, except embeddings typically use **hundreds or thousands** of numbers per token instead of just 2.

**Why represent words as vectors — what does this actually achieve?**

> *"Words with similar meaning are close in the vector space. The model can compute similarities and make better predictions."*

**A 2D visualization example** makes this concrete — even though real embeddings use hundreds/thousands of dimensions, this simplifies down to just 2 dimensions so it can be plotted and seen visually:

| Cluster | Example Words |
|---|---|
| Celestial objects | sun, moon, star |
| Directions | east, west, north, south |
| Royal family | king, queen, prince |
| Actions | run, walk, jump |

- Words with **related meanings end up positioned close together** in this space (e.g., "sun," "moon," "star" cluster together as celestial objects).
- Words with **unrelated meanings end up far apart** (e.g., "king" and "jump" have no real semantic connection, so they sit in very different regions).
- This positioning **isn't manually programmed** — it **emerges automatically** from the training process, as the model learns, from massive amounts of real text, which words tend to appear in similar contexts (a core distributional-language principle: *"words that appear in similar contexts tend to have similar meanings"*).

**Why this matters for prediction:** because "sun" and "moon" end up numerically close together as vectors, the model can naturally recognize that they're related concepts, and use that mathematical closeness to make smarter predictions — e.g., if "sun" appeared in similar contexts before, "moon" is more likely to be a sensible prediction in a similar new context, purely because their vectors are close in this learned space.

> **Beginner analogy for the whole tokenization → embedding pipeline:** think of it like a translation process — first, a sentence is chopped into individual words (tokenization), then each word is looked up in a very sophisticated "dictionary" that doesn't give a text definition, but instead gives a **precise numeric fingerprint** capturing that word's meaning and relationships to every other word the model knows (embedding). Only once every word has this numeric fingerprint can the model's internal math (the Transformer/attention mechanism) actually process the sentence and predict what comes next.

---

**Summary — what this section covers:**

| Concept | Purpose |
|---|---|
| LLM (definition) | A model that predicts the next token in a sequence, based on learned patterns |
| NLP | The broader AI field concerned with language understanding/generation |
| Interface vs. Model | ChatGPT/Claude.ai = software products; GPT/Claude = the underlying models |
| LLM as an ML model | Learns patterns from data (Deep Learning), rather than hard-coded rules |
| Parameters & model size | More parameters = more capacity to learn complex patterns |
| Transformer architecture | The neural network design (using "attention") that lets LLMs understand relationships between words |
| Tokenization | Breaking text into tokens (and numeric Token IDs) — the model's basic units of processing |
| Embeddings | Converting tokens into numeric vectors that capture meaning, positioning similar concepts close together |

This section lays the theoretical groundwork for LLMs — how they represent and process language internally — setting up for **Part 2: Agents**, where these models are extended with tools, memory, and the ability to take actions.

---

*Next: LLMs and Agents — Part 2, to be added separately.*
