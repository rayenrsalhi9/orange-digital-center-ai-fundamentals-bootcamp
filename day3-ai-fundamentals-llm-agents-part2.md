# AI Fundamentals Bootcamp — Day 3: LLMs and Agents (Part 2 — Hands-On, RAG & Projects)

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 15, 2026

---

## 18. Hands-On: Tokenization & Embeddings in Code

### 18.1 Tokenization with `tiktoken`

```python
%pip install tiktoken
from tiktoken._educational import *

text = 'The sun rises in the East.'

encoding = tiktoken.get_encoding('cl100k_base')

tokens = encoding.encode(text)
tokens
```

- **`tiktoken`** is OpenAI's official tokenization library — the actual tool used to convert text into tokens (the exact concept covered theoretically in Part 1, now seen in real code).
- `tiktoken.get_encoding('cl100k_base')` — loads a specific **encoding scheme**. `cl100k_base` is the tokenizer used by several OpenAI models — different models can use different tokenizer versions, each with a slightly different vocabulary and splitting rules.
- `encoding.encode(text)` — converts the text into a list of numeric **Token IDs** (exactly like the `464`, `1507`, etc. seen in the earlier tokenization slides).

```python
[encoding.decode([x]) for x in tokens]
```
- `encoding.decode([x])` — does the reverse: converts a Token ID back into its readable text piece.
- Wrapping this in a list comprehension decodes **each token individually**, letting you see exactly how the sentence was split — e.g., it might reveal that `"East."` was split into `"East"` and `"."` as two separate tokens, or that punctuation/capitalization affects splitting in non-obvious ways.
- **Why this matters:** this is the most concrete, hands-on way to *see* tokenization happen — confirming it's not always "one token per word" as simplified slide examples suggest; real tokenizers can split unusual words, punctuation, or subwords in less intuitive ways.

### 18.2 Embeddings with `sentence-transformers`

```python
%pip install -U sentence-transformers
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
```

**What is `sentence-transformers`?**

- **`sentence-transformers`** is an **open-source** Python library specifically built for generating high-quality **embeddings** for sentences and words — a practical tool for turning text into those meaning-capturing numeric vectors.
- **Important distinction:** *each LLM has its own embedding model* — the *big* LLMs (GPT, Claude) have their own internal embedding layers as part of their architecture, but there are also **separate, standalone embedding models** — like this one — built specifically and *only* to produce embeddings, without doing full text generation. `sentence-transformers` is exactly this kind of specialized, open-source embedding tool.
- `'all-MiniLM-L6-v2'` — the specific pretrained model being loaded here; a small, efficient, widely-used sentence-embedding model.

**What is Hugging Face?**

- **Hugging Face** is a company and online platform that hosts a massive, open community **hub of pretrained AI models** (including embedding models like this one), datasets, and tools — widely regarded as the central "hub" of the open-source AI/ML ecosystem.
- Think of it like **GitHub, but specifically for AI models and datasets** — anyone can upload a trained model, and anyone else can download and use it directly in their own code (as done here with `all-MiniLM-L6-v2`, which is hosted on Hugging Face).
- **Why this matters:** state-of-the-art models don't always need to be trained from scratch — many high-quality, ready-to-use models are freely available and can be plugged directly into a project with just a few lines of code, exactly as shown here.

```python
words = ['king', 'queen', 'man', 'woman']
embeddings = model.encode(words)
embeddings
```
- `model.encode(words)` — runs each word through the embedding model, producing one numeric vector per word (the embedding concept, now generated live rather than shown as a slide example).

### 18.3 Vector Math — Dot Product & the Famous King/Queen Example

```python
original_queen_embedding = embeddings[1]
calculated_queen_embedding = embeddings[0] - embeddings[2] + embeddings[3]
```

- Recall the word order: `['king', 'queen', 'man', 'woman']` → indices `[0, 1, 2, 3]`.
- `embeddings[1]` = the **real** embedding vector for "queen" (as actually produced by the model).
- `embeddings[0] - embeddings[2] + embeddings[3]` = **king − man + woman** — a *calculated* vector, built purely through vector arithmetic.

**This is one of the most famous demonstrations in the entire embeddings field.** The idea being tested: if embeddings genuinely capture meaning and relationships, then the *mathematical relationship* between "king" and "man" (royalty, minus gender) should transfer if "woman" is swapped in — and the result should land very close to the actual embedding for "queen."

**In plain terms:** *"king is to man, as queen is to woman"* — and this analogy is being tested **purely through subtraction and addition of number lists**, with no explicit rule ever telling the model what a "king" or "queen" is.

```python
import numpy as np
print(np.dot(original_queen_embedding, calculated_queen_embedding))
```

**What is a Dot Product?**

- The **dot product** of two vectors is calculated by multiplying each corresponding pair of numbers together, then summing all those products into a single number.
- **In simple terms, for embeddings specifically:** the dot product is a way to measure **how similar/aligned two vectors are**. A **higher** dot product generally means the two vectors point in a more similar direction in that high-dimensional space — meaning the concepts they represent are more related.

**What this specific line does:** it computes the dot product between the *real* "queen" embedding and the *calculated* "king − man + woman" vector. **A high result confirms that the calculated vector landed very close in meaning to the actual "queen" embedding** — direct, numeric proof that the embedding space has genuinely learned the real-world relationship between these words, entirely from patterns in training data, with zero hard-coded rules.

> **Why this example is worth understanding deeply:** it's not just a neat trick — it's concrete evidence for the theoretical claim that words with similar meaning are close in the vector space. This demonstrates that embeddings don't just cluster *similar* words together — they capture **structured relationships** (like gender, royalty) that can be manipulated with simple arithmetic.

**Tying it together:** *an LLM is under the hood doing tokenization, embedding, and similarity* — this section has now hands-on demonstrated **all three** of these core mechanisms in sequence: text → tokens (18.1) → embeddings (18.2) → similarity via dot product (18.3). This is genuinely the core internal pipeline every LLM relies on before it ever gets to generating a response.

---

## 19. SDKs, LangChain, and LangGraph

### 19.1 What is an SDK?

- **SDK** stands for **Software Development Kit** — a pre-built package of tools, code, and documentation that makes it easier for developers to build applications that interact with a specific service or platform, **without having to write everything from scratch**.
- In the context of LLMs: an **LLM provider's SDK** (like the OpenAI SDK) gives developers ready-made functions to send prompts to the model and receive responses, handling technical details (authentication, formatting requests, parsing responses) behind the scenes.
- **Beginner analogy:** think of an SDK like a **toolkit with pre-assembled parts** — instead of manually wiring together raw electrical components to build a lamp, a kit is provided with the wiring already done, and only the needed pieces get plugged in.

**The OpenAI SDK, as an example:** a Python (and other languages) library that lets developers send requests directly to OpenAI's models and get responses back, using code specifically designed and maintained by OpenAI.

### 19.2 What is LangChain? LangChain vs. LangGraph

**What is LangChain?**

- **LangChain** is a popular open-source framework designed specifically to help developers build applications **powered by LLMs** — but with a key difference from using a raw provider SDK directly: LangChain is **provider-agnostic** and adds many reusable building blocks on top (prompt templates, chains, memory, tool integration, agents).
- Instead of being tied to one specific company's SDK (like OpenAI's), LangChain provides **one consistent way to work with many different LLM providers** (OpenAI, Anthropic, OpenRouter, and others) — the bootcamp code demonstrates this directly by connecting to models through **OpenRouter** (a service that provides unified access to many different LLMs) using LangChain's consistent interface.

**LangChain vs. LangGraph — the key difference:**

| | LangChain | LangGraph |
|---|---|---|
| **Core structure** | Builds mostly **linear/sequential chains** — step A → step B → step C | Builds **graphs** — flows that can branch, loop, and revisit previous steps |
| **Best for** | Simpler, more predictable pipelines (prompt → LLM → output) | Complex, stateful, multi-step agent behavior (e.g., an agent that might loop back, retry, or make decisions about what to do next) |
| **Relationship** | The foundational framework, with the core building blocks (prompts, models, tools) | Built *on top of* LangChain concepts, specifically for more advanced, non-linear agent workflows |

**Simple way to remember it:** LangChain is great for straightforward pipelines that flow in one direction; LangGraph is for when the application's logic needs to behave more like a flowchart — with decisions, loops, and branches — rather than a straight line.

> **Bootcamp scope note:** the hands-on code in this section primarily uses core LangChain concepts (agents, prompts, tools) — LangGraph's more advanced graph-based flows are good to know conceptually, but weren't the main focus of this specific coding session.

---

## 20. Hands-On: Building with LangChain

### Setting Up — API Keys & Installation

```python
from google.colab import userdata
userdata.get('OPENROUTER_API_KEY')

%pip install -qU langchain langchain-openrouter
```

- `userdata.get('OPENROUTER_API_KEY')` — a Google Colab-specific feature for securely storing and retrieving secret values (like API keys) without hard-coding them directly into the notebook (good security practice — never write API keys directly in code that might be shared).
- `langchain-openrouter` — the specific LangChain integration package that lets LangChain communicate with models through **OpenRouter** (a service that provides access to many different LLMs — open-source and commercial — through one unified API).

### Creating a Basic Agent

```python
from langchain.agents import create_agent

openrouter_llm = create_agent(
    model="openrouter:openai/gpt-oss-20b:free",
    system_prompt="You are a helpful assistant",
)
```

- `create_agent(...)` — LangChain's function for setting up a usable LLM-powered agent in just a few lines.
- `model="openrouter:openai/gpt-oss-20b:free"` — specifies *which* model to use, and *through which provider* — here, a free, open-source model (`gpt-oss-20b`) accessed via OpenRouter.
- `system_prompt="You are a helpful assistant"` — sets the **system prompt**: a special instruction given to the model *before* any user conversation starts, defining its role, behavior, or personality. This isn't something the end user typically sees or writes — it's set by the developer to shape how the model behaves throughout the conversation.

```python
response = openrouter_llm.invoke(
    {"messages": [{"role": "user", "content": "What is the capital of Egypt?"}]}
)
print(response["messages"][-1].content_blocks)
```

- `.invoke(...)` — sends a request to the model and waits for its response (this is the standard LangChain pattern for running any chain or agent).
- The input follows a **messages format** — a list of message objects, each with a `role` (`"user"`, `"assistant"`, `"system"`) and `content` — this structured format is how conversations are represented when talking to LLMs programmatically (as opposed to a single plain string).
- `response["messages"][-1]` — grabs the **last message** in the response (the model's reply), and `.content_blocks` accesses its actual text content.

### Prompt Templates — Reusable, Parameterized Prompts

```python
from langchain_core.prompts import ChatPromptTemplate

birthday_prompt = ChatPromptTemplate.from_template(
    """
      You are an AI that wishes happy birthday to people.
      Greet the person by name {name}.
      Make the answer short.
    """
)
```

- A **Prompt Template** lets a prompt be defined with **placeholders** (here, `{name}`) that get filled in dynamically later — instead of manually rewriting the entire prompt text every time with a different name hardcoded in.
- **Beginner analogy:** like a form letter with a blank space for "Dear ___," — the overall structure/wording stays the same, but the specific detail changes each time it's used.

```python
birthday_chain = birthday_prompt | openrouter_llm
```

- The **`|` (pipe) operator** here isn't Python's bitwise OR — in LangChain, it's used to **chain components together**, meaning "take the output of the thing on the left, and feed it as input into the thing on the right."
- This creates a **chain**: `birthday_prompt` (fills in the template) → `openrouter_llm` (generates a response based on that filled-in prompt) — connecting directly to the "Chain" part of LangChain's name, and the "linear pipeline" description from the LangChain vs. LangGraph comparison above.

```python
name = input('What is your name: ')
result = birthday_chain.invoke({"name": name})
print(result)
```

- `.invoke({"name": name})` — runs the entire chain: the user's inputted name fills the `{name}` placeholder in the template, the completed prompt is sent to the model, and the model's birthday message comes back as `result`.

### Structured Output — Getting Predictable, Typed Responses

```python
from pydantic import BaseModel

class Course(BaseModel):
    name: str
    description: str
```

- **Pydantic** is a Python library for defining **data models** — precise, typed structures that describe exactly what shape a piece of data should have.
- `class Course(BaseModel)` — defines a `Course` structure with exactly two fields: `name` (must be a string) and `description` (must be a string).
- **Why this matters here:** by default, an LLM's response is just free-form text — great for chatting, but unpredictable if the result needs to reliably fit into a specific structure (e.g., to store in a database, or plug into another program).

```python
structured_llm = create_agent(
    model="openrouter:openai/gpt-oss-20b:free",
    response_format=Course,
)

structured_llm_response = structured_llm.invoke(
    {"messages": [{"role": "user", "content": "Create a Python course"}]}
)
print(structured_llm_response)
```

- `response_format=Course` — tells the agent to constrain its output to **exactly match** the `Course` structure defined above, rather than returning free-flowing text.
- **The result:** instead of a paragraph describing a Python course, the model returns data cleanly organized into `name` and `description` fields — directly usable by other code (e.g., automatically saving it into a course-listing app's database), without needing to manually parse or guess at unstructured text.
- **Real-world relevance:** this is exactly the kind of technique used to connect LLMs reliably into larger software systems — turning a naturally "fuzzy" text generator into a predictable, structured data source when needed.

### Tools — Letting the Model Take Actions

```python
%pip install requests
from langchain_core.tools import tool

@tool
def get_latest_weather(location: str):
  """
  Get the latest weather for a given location.
  """
  return "Weather is clear and sunny"
```

- **This is the beginning of "Agents" in the fullest sense** — up to this point, the model could only generate text. A **tool** gives it the ability to actually **call a real function** — running real code, potentially fetching real external data — as part of formulating its response.
- `@tool` — a **decorator** (a Python feature that wraps extra behavior around a function) that registers this plain Python function as a tool the LLM is allowed to use.
- The **docstring** (the triple-quoted text describing what the function does) isn't just documentation for humans — the LLM itself reads this description to understand **when and why** it should choose to call this specific tool.
- In this simplified teaching example, `get_latest_weather` doesn't actually call a real weather API — it just returns a fixed, hardcoded string (`"Weather is clear and sunny"`) — but the pattern is exactly what a real implementation would follow, just swapping in a genuine API call (hence `%pip install requests` being installed alongside it, hinting at the real-world version of this pattern).

```python
weather_response = get_latest_weather.invoke({"location": "New York"})
print(weather_response)
```
- Testing the tool **directly**, on its own, without involving the LLM at all yet — confirming it works as a normal function first.

```python
weather_llm = create_agent(
    model="openrouter:openai/gpt-oss-20b:free",
    tools=[get_latest_weather],
    system_prompt="You are a helpful assistant",
)

weather_response = weather_llm.invoke(
    {"messages": [{"role": "user", "content": "What is the latest weather in New York?"}]}
)
print(weather_response)
```

- `tools=[get_latest_weather]` — this is the critical addition: now the agent **knows this tool exists** and can choose to use it.
- **What actually happens when this runs:** the model receives the question, recognizes (based on the tool's description) that answering it accurately requires up-to-date weather information it doesn't inherently know, **decides to call** `get_latest_weather("New York")`, receives that function's return value back, and then uses it to generate its final natural-language answer.
- **This is the essential leap from "LLM" to "Agent":** a plain LLM can only generate text based on patterns learned during training (frozen at a point in time, no access to live/external information). An **Agent** is an LLM equipped with the ability to **decide when to call external tools/functions**, use their real results, and incorporate that fresh information into its response — extending it far beyond just "predicting the next token" into genuinely **taking actions** and **retrieving real data**.

---

## 21. Fine-Tuning vs. RAG

### 21.1 What is Fine-Tuning?

- **Fine-tuning** is the process of taking an already-trained (pretrained) LLM, and **continuing to train it further** on a smaller, specific dataset — adjusting the model's internal parameters so it becomes specialized for a particular task, domain, or style.
- **Beginner analogy:** think of a general doctor (the pretrained LLM, broadly knowledgeable) who then goes through **additional specialized training** to become a cardiologist — they don't relearn medicine from scratch, but they adjust and deepen their existing knowledge toward a specific specialty.

### 21.2 Why Fine-Tuning Was Often Too Expensive — The Shift to RAG

Fine-tuning was expensive in cost and many other reasons — this is exactly why the field moved toward RAG instead.

**Why fine-tuning has real drawbacks:**

| Drawback | Explanation |
|---|---|
| **Cost** | Requires significant computing power (often specialized hardware) to retrain even part of a large model |
| **Time** | Can take substantial time to prepare data and actually run the training process |
| **Staleness** | Once fine-tuned, the model's added "knowledge" is frozen again — if the underlying facts change, the model needs to be fine-tuned *again* |
| **Data requirements** | Needs a reasonably sized, well-prepared dataset specific to the target task/domain |
| **Rigidity** | Hard to quickly swap in new information — updating the model's specialized knowledge isn't as simple as just adding a new document |

**This combination of drawbacks led the field toward a different solution: RAG** — a way to give a model access to specific, current, or specialized information, **without** the expense and rigidity of actually retraining it.

---

## 22. RAG (Retrieval-Augmented Generation)

### 22.1 What is RAG?

- **RAG (Retrieval-Augmented Generation)** is a technique that combines an LLM with an **external knowledge source** — instead of relying purely on what the model memorized during training, the model **retrieves relevant information** from an external source **at the moment of answering**, and uses that retrieved information to generate a more accurate, grounded response.
- **In plain terms:** rather than fine-tuning a model to permanently "know" new information, RAG instead gives the model a way to **look things up on demand**, every time it's asked a question — similar to how a person might use a reference book or search engine while answering a question, rather than memorizing the entire book beforehand.

### 22.2 When RAG is Used, and Why It Matters

**Common use cases:**

- Building a chatbot that can answer questions about a **company's internal documents** (policies, product manuals, support tickets) — information the base LLM was never trained on.
- Keeping responses **up to date** with recent information, without needing to retrain the entire model every time something changes.
- Reducing **hallucination** (the LLM confidently generating incorrect information) by grounding responses in real, retrievable source material rather than relying purely on the model's internal, sometimes-imperfect memorized patterns.

**Why it matters — RAG vs. Fine-Tuning, side by side:**

| | Fine-Tuning | RAG |
|---|---|---|
| How knowledge is added | Baked into the model's parameters through retraining | Retrieved fresh from an external source at question-time |
| Cost to update | High — requires retraining | Low — just update the external knowledge source (e.g., add/edit documents) |
| Speed to update | Slow | Fast — changes are reflected immediately |
| Best for | Teaching a model a new *style*, *format*, or *specialized skill* | Giving a model access to *specific facts/documents* it wasn't trained on |

### 22.3 How is RAG Built? The General Pipeline

Combining embeddings knowledge with this new context, a typical RAG pipeline generally follows these steps:

1. **Prepare the knowledge source** — collect the documents/data the model should be able to reference (e.g., a company's internal policy documents).
2. **Chunk the documents** — break large documents into smaller, manageable pieces (since retrieving one giant document at once isn't practical or precise).
3. **Embed each chunk** — convert each piece of text into a numeric embedding vector — capturing its meaning numerically.
4. **Store the embeddings in a vector database** — a specialized type of database designed to store and efficiently search through embedding vectors (this is where **Chroma** comes in — see below).
5. **At question-time:** convert the user's question into an embedding too, then **search the vector database** for the stored chunks whose embeddings are most similar (closest in vector space — recall the dot product/similarity concept from Section 18.3) to the question's embedding.
6. **Retrieve the most relevant chunks**, and insert them into the prompt sent to the LLM, alongside the original question.
7. **The LLM generates its final answer**, now informed by this retrieved, relevant real information — rather than relying purely on what it memorized during training.

**Beginner analogy for the whole RAG pipeline:** imagine an "open-book exam" — instead of a student trying to memorize an entire textbook beforehand (fine-tuning), they're allowed to **quickly flip to the most relevant page** based on the exact question asked (retrieval), read that specific section, and then write their answer using both their general knowledge *and* that specific, relevant passage (generation) — producing a more accurate, grounded answer than relying on memory alone.

### 22.4 What is Chroma?

- **Chroma** is an open-source **vector database** — a specialized type of database built specifically to store embedding vectors (Step 4 above) and perform fast **similarity search** — finding which stored vectors are closest/most similar to a given query vector.
- **Why a "regular" database isn't ideal here:** traditional databases (like a SQL database) are built to search by exact matches or defined conditions (e.g., "find all rows where `age = 25`") — but RAG needs to search by **meaning/similarity** ("find the chunks of text most *semantically similar* to this question"), which requires comparing high-dimensional vectors — a fundamentally different kind of search that vector databases like Chroma are purpose-built for.
- Chroma specifically is popular for its simplicity — it's commonly used in smaller-scale or prototype RAG projects (like the kind built in a bootcamp setting) because it's lightweight and easy to set up compared to larger, more complex vector database systems.

---

## 23. Certification Projects Overview

To complete the bootcamp's certification, two projects are required, directly tying together everything covered across all three days:

| Project | Focus | Key Topics Applied |
|---|---|---|
| **Project 1** | ML Project | A complete machine learning project using a real dataset, following the full CRISP-DM methodology — data understanding, preparation, modeling, evaluation, and deployment, matching the Titanic project walkthrough |
| **Project 2** | AI Chatbot | Building a chatbot using LangChain, incorporating the LLM/Agent concepts from this Day 3 section — models, prompts, tools, and potentially RAG for grounding responses in specific knowledge |

**Why these two projects make sense as a capstone pairing:** they mirror the two major "halves" of this entire bootcamp — **classic/traditional Machine Learning** (Days 1–3's CRISP-DM/Titanic work) and **modern LLM-based AI development** (this section's tokenization, embeddings, LangChain, agents, and RAG) — together representing the two dominant, complementary tracks of AI work in the industry today.

---

**Summary — what this section covers:**

| Concept | Purpose |
|---|---|
| `tiktoken` | Real, hands-on tokenization — text into Token IDs and back |
| `sentence-transformers` / Hugging Face | Open-source embedding models, and the open community hub they come from |
| Dot product & king/queen example | Concrete proof that embeddings capture real semantic relationships |
| SDK | Pre-built tools for interacting with a specific service/provider |
| LangChain vs. LangGraph | Linear chains vs. branching/looping graph-based agent workflows |
| `create_agent`, `.invoke()` | Core LangChain patterns for running an LLM-powered agent |
| Prompt Templates | Reusable, parameterized prompts |
| Structured Output (Pydantic) | Forcing LLM responses into a predictable, typed data structure |
| Tools (`@tool`) | Giving an LLM the ability to call real functions — the core of "Agents" |
| Fine-tuning | Retraining a model on specialized data — powerful, but costly and rigid |
| RAG | Retrieving relevant external information at question-time, instead of retraining |
| Chroma | A vector database for storing and searching embeddings by similarity |
| Certification Projects | The two capstone projects tying together classic ML and modern LLM/Agent skills |

This section completes the LLM & Agents theory-to-practice arc — from raw tokenization all the way to a functioning tool-using agent and the broader RAG pattern — closing out the full three-day bootcamp curriculum.
