"""
Resume NLP Parser
=================
Uses NLTK for:
  - Tokenization     (word + sentence)
  - POS Tagging      (Noun, Verb, Adjective etc.)
  - NER              (Person, Organization, Location, Date)
  - Lemmatization    (running -> run, managed -> manage)

Run:  python resume_parser.py
"""

import re
import json
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from collections import Counter

# ─────────────────────────────────────────────
# 1. Download required NLTK data (first run only)
# ─────────────────────────────────────────────
def download_nltk_data():
    packages = [
        "punkt",
        "punkt_tab",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "maxent_ne_chunker",
        "maxent_ne_chunker_tab",
        "words",
        "stopwords",
        "wordnet",
    ]
    print("Checking NLTK data...")
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    print("NLTK data ready.\n")


# ─────────────────────────────────────────────
# 2. Helper: Extract Contact Info via Regex
# ─────────────────────────────────────────────
def extract_contact_info(text):
    email = re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    phone = re.findall(
        r"(\+?\d[\d\s\-().]{7,}\d)", text
    )
    linkedin = re.findall(r"linkedin\.com/in/[\w\-]+", text, re.IGNORECASE)

    return {
        "email": email[0] if email else None,
        "phone": phone[0].strip() if phone else None,
        "linkedin": linkedin[0] if linkedin else None,
    }


# ─────────────────────────────────────────────
# 3. STEP 1 — Tokenization
# ─────────────────────────────────────────────
def tokenize(text):
    """
    Tokenize resume text into sentences and words.
    FIX: Uses resume-aware line splitting instead of NLTK sent_tokenize
    because resumes use bullet points and short lines — not full paragraphs.
    Each non-empty line is treated as one sentence/unit.
    """
    # Resume-aware: every non-empty line = one sentence unit
    line_sentences = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and len(line.strip()) > 3
    ]

    all_words = word_tokenize(text)
    word_tokens = [w for w in all_words if w.isalpha()]
    unique_words = set(w.lower() for w in word_tokens)

    return {
        "sentences": line_sentences,
        "word_tokens": word_tokens,
        "total_sentences": len(line_sentences),
        "total_words": len(word_tokens),
        "unique_words": len(unique_words),
    }


# ─────────────────────────────────────────────
# 4. STEP 2 — Lemmatization
# ─────────────────────────────────────────────
# Map POS tag prefixes to WordNet POS
POS_MAP = {
    "J": "a",   # Adjective
    "V": "v",   # Verb
    "N": "n",   # Noun
    "R": "r",   # Adverb
}

def get_wordnet_pos(treebank_tag):
    return POS_MAP.get(treebank_tag[0], "n")  # default to noun


def lemmatize_tokens(word_tokens):
    """
    Lemmatize each word using its POS context.
    Returns list of (original, lemma) pairs.
    """
    lemmatizer = WordNetLemmatizer()
    tagged = pos_tag(word_tokens)
    lemmatized = []
    for word, tag in tagged:
        wn_pos = get_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word.lower(), pos=wn_pos)
        lemmatized.append({
            "original": word,
            "lemma": lemma,
            "pos_tag": tag,
        })
    return lemmatized


# ─────────────────────────────────────────────
# 5. STEP 3 — POS Tagging Summary
# ─────────────────────────────────────────────
# Common action verbs found in resumes
RESUME_ACTION_VERBS = {
    "led", "managed", "developed", "built", "designed", "implemented",
    "created", "improved", "optimized", "deployed", "architected",
    "collaborated", "mentored", "delivered", "launched", "maintained",
    "worked", "lead", "manage", "develop", "build", "design", "implement",
    "create", "improve", "optimize", "deploy", "architect", "collaborate",
    "mentor", "deliver", "launch", "maintain", "coordinated", "supervised",
    "analyzed", "researched", "presented", "negotiated", "established",
    "streamlined", "automated", "integrated", "migrated", "scaled",
}

def pos_summary(lemmatized_tokens, stop_words):
    """
    Extract top nouns, verbs, and adjectives after removing stopwords.
    Also isolates action verbs specifically used in resumes.
    """
    nouns, verbs, adjectives, action_verbs = [], [], [], []

    for item in lemmatized_tokens:
        word = item["original"]
        lemma = item["lemma"]
        tag = item["pos_tag"]
        lower = word.lower()

        if lower in stop_words or len(word) <= 2:
            continue

        if tag.startswith("NN"):                        # Noun
            nouns.append(lemma)
        elif tag.startswith("VB"):                      # Verb
            verbs.append(lemma)
            if lower in RESUME_ACTION_VERBS or lemma in RESUME_ACTION_VERBS:
                action_verbs.append({"original": word, "lemma": lemma})
        elif tag.startswith("JJ"):                      # Adjective
            adjectives.append(lemma)

    # Deduplicate action verbs
    seen = set()
    unique_action_verbs = []
    for av in action_verbs:
        if av["lemma"] not in seen:
            seen.add(av["lemma"])
            unique_action_verbs.append(av)

    top_nouns = [w for w, _ in Counter(nouns).most_common(10)]
    top_verbs = [w for w, _ in Counter(verbs).most_common(10)]
    top_adj   = [w for w, _ in Counter(adjectives).most_common(6)]

    return {
        "nouns": top_nouns,
        "verbs": top_verbs,
        "adjectives": top_adj,
        "action_verbs": unique_action_verbs,
    }


# ─────────────────────────────────────────────
# 6. STEP 4 — Named Entity Recognition (NER)
# ─────────────────────────────────────────────
def extract_entities(text):
    """
    Use NLTK's ne_chunk to extract:
      PERSON, ORGANIZATION (ORG), GPE (Location), DATE
    Also use regex for EMAIL extraction.

    FIX: Filters out false positives — tech terms, skills, and
    section headers that NLTK wrongly labels as PERSON/GPE/ORG.
    NLTK was trained on news text, not resumes, so it misclassifies
    tech words like Python, Docker, React as named entities.
    """
    # Words to EXCLUDE from NER (skills, section headers, common words)
    FALSE_POSITIVE_WORDS = {
        # Tech skills that NLTK misclassifies
        "python", "java", "javascript", "typescript", "react", "angular",
        "vue", "flask", "django", "docker", "kubernetes", "aws", "azure",
        "gcp", "linux", "git", "github", "sql", "html", "css", "node",
        "nodejs", "rest", "restful", "api", "apis", "mongodb", "mysql",
        "postgresql", "redis", "agile", "scrum", "bash", "tensorflow",
        "pytorch", "pandas", "numpy", "scala", "kotlin", "swift",
        # Resume section headers
        "experience", "education", "skills", "projects", "certifications",
        "summary", "objective", "profile", "contact",
        # Verbs wrongly tagged
        "automated", "managed", "integrated", "worked", "developed",
        "built", "strong", "motivated", "skilled",
        # Short/noise words
        "junior", "senior", "website", "system",
    }

    sentences = sent_tokenize(text)
    entities = []
    seen = set()

    for sent in sentences:
        tokens = word_tokenize(sent)
        tagged = pos_tag(tokens)
        chunked = ne_chunk(tagged, binary=False)

        for chunk in chunked:
            if hasattr(chunk, "label"):
                entity_text = " ".join(c[0] for c in chunk)
                label = chunk.label()

                # Normalize label
                if label == "ORGANIZATION":
                    label = "ORG"

                # Skip if any word in entity is a known false positive
                entity_lower = entity_text.lower()
                words_in_entity = entity_lower.split()
                if any(w in FALSE_POSITIVE_WORDS for w in words_in_entity):
                    continue

                # Skip very short or all-uppercase section headers
                if len(entity_text) <= 1:
                    continue
                if entity_text.isupper() and len(entity_text) > 3:
                    continue
                # Skip if entity contains digits only
                if re.match(r"^\d+$", entity_text):
                    continue

                key = (entity_lower, label)
                if key not in seen:
                    seen.add(key)
                    entities.append({
                        "text": entity_text,
                        "label": label,
                        "context": sent[:70] + "..." if len(sent) > 70 else sent,
                    })

    # Add emails as entities
    emails = re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    for email in emails:
        entities.append({
            "text": email,
            "label": "EMAIL",
            "context": "Contact information",
        })

    # Detect dates with regex (e.g. 2019-2021, 2022-Present)
    date_patterns = re.findall(
        r"\b(20\d{2}[–\-]20\d{2}|20\d{2}[–\-]Present|20\d{2})\b",
        text,
    )
    for dp in date_patterns:
        key = (dp.strip().lower(), "DATE")
        if key not in seen:
            seen.add(key)
            entities.append({
                "text": dp.strip(),
                "label": "DATE",
                "context": "Timeline / Duration",
            })

    return entities


# ─────────────────────────────────────────────
# 7. Skills Extractor (keyword matching)
# ─────────────────────────────────────────────
KNOWN_SKILLS = {
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "scala", "kotlin", "swift", "r", "matlab", "php", "ruby",
    # Web
    "react", "angular", "vue", "node.js", "nodejs", "django", "flask",
    "fastapi", "express", "html", "css", "rest", "graphql",
    # Data
    "pandas", "numpy", "tensorflow", "pytorch", "scikit-learn", "keras",
    "spark", "hadoop", "kafka", "airflow", "sql", "nosql",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "sqlite", "oracle",
    "elasticsearch", "cassandra", "dynamodb",
    # Cloud / DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "git", "github", "gitlab", "linux", "bash",
    # Tools / Methods
    "agile", "scrum", "jira", "ci/cd", "microservices", "api", "mvc",
    "tdd", "oop", "figma", "tableau", "power bi",
    # Soft skills
    "leadership", "communication", "teamwork", "problem-solving",
    "mentoring", "collaboration", "management",
}

def extract_skills(text, lemmatized_tokens):
    """
    Match words/phrases against a known skill dictionary.
    Also checks lemmas to catch 'managing' -> 'management'.
    """
    text_lower = text.lower()
    found = set()

    # Direct phrase match in full text
    for skill in KNOWN_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.add(skill)

    # Lemma match
    for item in lemmatized_tokens:
        if item["lemma"].lower() in KNOWN_SKILLS:
            found.add(item["lemma"].lower())

    return sorted(list(found))


# ─────────────────────────────────────────────
# 8. Candidate Name Extractor
# ─────────────────────────────────────────────
def extract_candidate_name(text, entities):
    """
    Extract candidate name reliably.
    FIX: Prioritize the very first non-empty line of the resume
    (almost always the candidate's name) instead of relying on
    NLTK NER which misclassifies names in resume context.
    """
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]

    # Strategy 1: First line with 2-4 words, all capitalized, no digits or symbols
    for line in lines[:3]:
        parts = line.split()
        if (2 <= len(parts) <= 4
                and all(p[0].isupper() for p in parts if p.isalpha())
                and not any(c.isdigit() for c in line)
                and "@" not in line and "|" not in line and ":" not in line):
            return line

    # Strategy 2: From NER PERSON entities in first 3 lines
    first_block = "\n".join(lines[:3])
    for ent in entities:
        if ent["label"] == "PERSON" and ent["text"] in first_block:
            name = ent["text"]
            # Must look like a real name (2 words, not a tech term)
            if len(name.split()) >= 2:
                return name

    return lines[0] if lines else "Unknown"


# ─────────────────────────────────────────────
# 9. Experience Keywords (top nouns from context)
# ─────────────────────────────────────────────
def extract_experience_keywords(text, pos_nouns):
    """
    Extract important multi-word phrases (noun phrases) from experience section.
    Falls back to top POS nouns.
    """
    # Try to isolate experience section
    exp_match = re.search(
        r"(EXPERIENCE|WORK EXPERIENCE|EMPLOYMENT)(.*?)(EDUCATION|SKILLS|PROJECTS|$)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    section = exp_match.group(2) if exp_match else text

    # Extract meaningful nouns from section (already from POS)
    stop = {"•", "-", "|", "/"}
    words = [w for w in word_tokenize(section) if w.isalpha() and len(w) > 3]
    tagged = pos_tag(words)
    nouns = [
        w.lower() for w, t in tagged
        if t.startswith("NN") and w.lower() not in stopwords.words("english")
    ]
    top = [w for w, _ in Counter(nouns).most_common(10)]
    return top if top else pos_nouns[:10]


# ─────────────────────────────────────────────
# 10. MAIN PIPELINE
# ─────────────────────────────────────────────
def parse_resume(text):
    """
    Full NLP pipeline:
    text -> tokenize -> lemmatize -> POS tag -> NER -> skills -> JSON
    """
    stop_words = set(stopwords.words("english"))

    print("→ Step 1: Tokenizing...")
    token_data = tokenize(text)

    print("→ Step 2: Lemmatizing...")
    lemmatized = lemmatize_tokens(token_data["word_tokens"])

    print("→ Step 3: POS Tagging...")
    pos_data = pos_summary(lemmatized, stop_words)

    print("→ Step 4: Named Entity Recognition...")
    entities = extract_entities(text)

    print("→ Extracting Skills...")
    skills = extract_skills(text, lemmatized)

    print("→ Extracting Contact Info...")
    contact = extract_contact_info(text)

    print("→ Identifying Candidate...")
    name = extract_candidate_name(text, entities)

    print("→ Extracting Experience Keywords...")
    exp_keywords = extract_experience_keywords(text, pos_data["nouns"])

    # Build final structured output
    result = {
        "candidate": {
            "name": name,
            "email": contact["email"],
            "phone": contact["phone"],
            "linkedin": contact["linkedin"],
            "location": next(
                (e["text"] for e in entities if e["label"] == "GPE"), None
            ),
        },
        "entities": entities,
        "skills": skills,
        "action_verbs": pos_data["action_verbs"],
        "experience_keywords": exp_keywords,
        "pos_summary": {
            "nouns": pos_data["nouns"],
            "verbs": pos_data["verbs"],
            "adjectives": pos_data["adjectives"],
        },
        "tokens": {
            "total_words": token_data["total_words"],
            "total_sentences": token_data["total_sentences"],
            "unique_words": token_data["unique_words"],
        },
    }

    return result


# ─────────────────────────────────────────────
# 11. Run
# ─────────────────────────────────────────────
SAMPLE_RESUME = """
John Smith
Email: john.smith@email.com | Phone: +1-555-0123 | LinkedIn: linkedin.com/in/johnsmith
Location: San Francisco, CA

PROFESSIONAL SUMMARY
Experienced software engineer with 5 years of experience building scalable web applications.
Passionate about solving complex problems and leading cross-functional teams at Google and Microsoft.

EXPERIENCE
Senior Software Engineer — Google, Mountain View, CA (2021–Present)
- Led development of microservices architecture serving 10M+ users
- Managed and mentored a team of 6 junior developers
- Collaborated with product teams to deliver features on time

Software Engineer — Microsoft, Redmond, WA (2019–2021)
- Developed and maintained RESTful APIs using Python and Django
- Improved system performance by optimizing database queries
- Worked closely with designers to implement responsive UI components

EDUCATION
B.Tech in Computer Science — Stanford University, Stanford, CA (2015–2019)

SKILLS
Python, JavaScript, React, Node.js, Docker, Kubernetes, AWS, PostgreSQL, Git, Agile
"""

if __name__ == "__main__":
    import sys
    import os

    download_nltk_data()

    print("=" * 55)
    print("       RESUME NLP PARSER")
    print("  Tokenize | Lemmatize | POS Tag | NER")
    print("=" * 55)

    resume_text = ""

    # ── METHOD 1: File passed as argument ──────────────────
    # Usage:  python resume_parser.py resume.txt
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            sys.exit(1)
        with open(file_path, "r", encoding="utf-8") as f:
            resume_text = f.read().strip()
        print(f"📄 Loaded from file: {file_path}\n")

    # ── METHOD 2: resume.txt in same folder ────────────────
    # Just place your resume.txt next to this script and run
    elif os.path.exists("resume.txt"):
        with open("resume.txt", "r", encoding="utf-8") as f:
            resume_text = f.read().strip()
        print("📄 Loaded from: resume.txt\n")

    # ── METHOD 3: Paste in terminal ────────────────────────
    else:
        print("\nChoose input method:")
        print("  [1] Paste resume text now")
        print("  [2] Use built-in sample resume")
        print()
        choice = input("Enter 1 or 2: ").strip()

        if choice == "1":
            print("\nPaste your resume below.")
            print("When done: press Enter, then Ctrl+Z (Windows) or Ctrl+D (Mac/Linux)\n")
            lines = []
            try:
                while True:
                    line = input()
                    lines.append(line)
            except EOFError:
                pass
            resume_text = "\n".join(lines).strip()

        if not resume_text:
            print("\n[Using built-in sample resume]\n")
            resume_text = SAMPLE_RESUME

    # ── Run NLP Pipeline ───────────────────────────────────
    print("─" * 55)
    result = parse_resume(resume_text)
    print("─" * 55)

    print("\n✅ RESULT (Structured JSON):\n")
    print(json.dumps(result, indent=2))

    # Save output to file
    with open("resume_output.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n💾 Saved to: resume_output.json")
