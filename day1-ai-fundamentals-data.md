# AI Fundamentals Bootcamp — Day 1: Understanding Data

**Program:** Summer Dev — Orange Digital Center
**Session:** Intelligence Artificielle – Les fondamentaux
**Trainer:** Fedi Abdouli, IT Manager – OPUSLAB
**Date:** August 13, 2026

---

## 1. Introduction to Data

### What is Data?

- Data = raw facts, figures, or observations that on their own don't yet carry meaning — they need context or processing to become useful.
- Think of it as the "ingredients" — information becomes a "meal" (insight/knowledge) only once it's collected, organized, and interpreted.

### Types of Data

| Type | Description | Example |
|---|---|---|
| Structured | Organized in rows/columns, fits neatly into databases or spreadsheets | Excel sheet, SQL table |
| Unstructured | No predefined format | Images, videos, free text, audio |
| Semi-structured | Has some organizational markers but isn't strictly tabular | JSON, XML, log files |

### Why Does Data Matter Today?

- AI/ML models are only as good as the data they're trained on — "garbage in, garbage out."
- Businesses use data to make decisions instead of relying on guesswork (data-driven decision making).
- The explosion of digital devices, apps, and sensors (IoT) means we generate data constantly — often called the "data economy" or the "data is the new oil" analogy.

---

## 2. Sources of Data

### By Origin

| Source Type | Description | Example |
|---|---|---|
| Primary Data | Collected firsthand, directly for a specific purpose | A survey you design and run yourself |
| Secondary Data | Already collected by someone else, reused for your purpose | A public dataset from Kaggle |

### By Where It Physically/Digitally Comes From

- **Databases** — structured storage systems (SQL/NoSQL) used by companies, apps, hospitals, banks, etc.
- **Web & Social Media** — posts, comments, likes, browsing behavior, reviews
- **Sensors & IoT devices** — smart devices, wearables, industrial sensors (temperature, GPS, etc.)
- **Transactions** — purchases, banking activity, app usage logs
- **Public/Open Data Platforms** — Kaggle, government open-data portals, academic datasets
- **Surveys & Forms** — manually collected responses

### By Format Source

- Text files, spreadsheets, APIs, images, audio, video, scraped web pages

### Practical Note

Importing a dataset from **Kaggle** (as done in the bootcamp exercise) is a textbook example of **secondary, open-source data** — someone else collected/cleaned it (partially), and it was reused here for learning/analysis purposes.

> **To revisit later:** not all data sources are equally trustworthy or clean. This ties into the concept of **data quality** (accuracy, completeness, consistency), which will likely be covered in more depth later in the bootcamp.

---

## 3. Uses of Data

| Use Case | Goal | Example |
|---|---|---|
| Decision Making | Guide strategy with evidence | Sales trend analysis |
| Automation | Reduce manual work | Workflow bots, report generation |
| AI/ML Training | Enable prediction/generation | LLMs, recommendation engines |
| Personalization | Improve user experience | Streaming recommendations |
| Monitoring | Detect & fix issues | Server/log analytics |
| Research | Discover insights | Kaggle dataset exploration |

### Detail

1. **Decision Making** — Businesses analyze data to guide strategy instead of relying on intuition alone (e.g., an e-commerce site analyzing purchase history to decide which products to promote).
2. **Automation** — Data feeds systems that trigger actions without human intervention (e.g., automating data extraction to generate reports instead of doing it manually).
3. **Training AI/ML Models** — The core focus of this bootcamp. Machine learning models "learn" patterns from historical data to make predictions or generate outputs on new data (e.g., an LLM trained on massive text datasets to generate human-like responses).
4. **Personalization** — Platforms use user data (behavior, preferences) to tailor experiences (e.g., Netflix/Spotify recommendations, targeted ads).
5. **Monitoring & Optimization** — Tracking performance over time to detect issues or improve systems (e.g., server logs used to detect downtime or performance bottlenecks).
6. **Research & Insights** — Academics, scientists, and analysts use data to discover trends, validate hypotheses, or produce reports (e.g., analyzing a Kaggle dataset to explore trends, correlations, or patterns — as practiced in the bootcamp exercise).

These uses are what motivate the shift from *theory* to *practice*: to actually work with data and unlock these use cases, tools like **Python, NumPy, and Pandas** come into play — covered in the next section of this report.

---

*Next section (Python Refresher, NumPy, Pandas) to be added separately.*
