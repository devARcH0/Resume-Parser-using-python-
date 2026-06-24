# Resume NLP Parser — Python

A pure Python NLP project using **NLTK** that parses a resume text and
outputs structured JSON — covering all 4 lab practicals:

| Practical              | Done by                          |
|------------------------|----------------------------------|
| Tokenization           | `sent_tokenize`, `word_tokenize` |
| Stemming/Lemmatization | `WordNetLemmatizer`              |
| POS Tagging            | `pos_tag`                        |
| NER                    | `ne_chunk`                       |

---

## Setup (do this once)

### 1. Install Python 3.8+
Make sure Python is installed: https://www.python.org/downloads/

### 2. Open this folder in VS Code
```
File → Open Folder → select resume_parser folder
```

### 3. Open VS Code Terminal (Ctrl + `)

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Run

```bash
python resume_parser.py
```

- Press **Enter** directly to use the built-in sample resume
- Or **paste your own resume**, then press Enter twice and:
  - **Windows:** `Ctrl + Z` then Enter
  - **Mac/Linux:** `Ctrl + D`

---

## Output

The script prints a full JSON result like:

```json
{
  "candidate": {
    "name": "John Smith",
    "email": "john.smith@email.com",
    "phone": "+1-555-0123",
    "linkedin": "linkedin.com/in/johnsmith",
    "location": "San Francisco"
  },
  "entities": [
    { "text": "John Smith", "label": "PERSON", "context": "..." },
    { "text": "Google",     "label": "ORG",    "context": "..." },
    { "text": "San Francisco", "label": "GPE", "context": "..." }
  ],
  "skills": ["aws", "docker", "python", "react", ...],
  "action_verbs": [
    { "original": "Led",      "lemma": "lead" },
    { "original": "Managed",  "lemma": "manage" },
    { "original": "Developed","lemma": "develop" }
  ],
  "experience_keywords": ["microservices", "architecture", "developer", ...],
  "pos_summary": {
    "nouns":      ["engineer", "team", "application", ...],
    "verbs":      ["lead", "develop", "build", ...],
    "adjectives": ["senior", "scalable", "junior", ...]
  },
  "tokens": {
    "total_words": 142,
    "total_sentences": 18,
    "unique_words": 98
  }
}
```

Results are also saved to **`resume_output.json`** automatically.

---

## Files

```
resume_parser/
├── resume_parser.py     ← Main NLP script
├── requirements.txt     ← Dependencies
├── README.md            ← This file
└── resume_output.json   ← Generated after running
```

---

## NLP Concepts Used

| Concept        | NLTK Function              | What it does                          |
|----------------|----------------------------|---------------------------------------|
| Tokenization   | `word_tokenize()`          | Splits text into individual words     |
| Sent. Tokenize | `sent_tokenize()`          | Splits text into sentences            |
| POS Tagging    | `pos_tag()`                | Labels each word: NN, VB, JJ etc.     |
| Lemmatization  | `WordNetLemmatizer`        | `running→run`, `managed→manage`       |
| NER            | `ne_chunk()`               | Finds People, Orgs, Locations, Dates  |
| Stopwords      | `stopwords.words('english')` | Removes common words like "the", "is" |
