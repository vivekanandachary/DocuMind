# DocuMind - answers questions from your documents, with sources
# Run a quick test with: python rag.py
#
# How it works (no internet or API key needed):
# 1. read the pages of every PDF / Word file
# 2. cut each page into small chunks
# 3. when a question comes, find the best chunks (TF-IDF + BM25 together)
# 4. answer with the best sentences from those chunks, and say where they came from
# If the documents do not contain the answer, it says so instead of guessing.

import math
import re
import time
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STOP_WORDS = set("""a an the of to in on for and or but is are was were be been am do does did
how what when where which who whom why can could should would will shall may might i me my we our
you your it its this that these those there here with from at by as about into than then so if not
no yes please tell give show many much long""".split())

# words that mean the question refers to the previous one
FOLLOW_UP_WORDS = {"it", "that", "this", "they", "them", "those", "these", "he", "she", "its"}

CHUNK_WORDS = 80          # about this many words in one chunk
MIN_MATCH = 0.5           # at least half of the question words must be in the best chunk
MIN_SCORE = 0.08          # and the TF-IDF similarity must be at least this


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    result = []
    for w in words:
        if w in STOP_WORDS:
            continue
        # very simple plural handling: days -> day
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        result.append(w)
    return result


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p for p in parts if p]


# ---------- reading files ----------

def read_pdf(file):
    from pypdf import PdfReader
    pages = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((number, text))
    return pages


def read_docx(file):
    from docx import Document
    paragraphs = [p.text for p in Document(file).paragraphs if p.text.strip()]
    # Word files have no fixed pages, so every 15 paragraphs counts as one "section"
    pages = []
    for i in range(0, len(paragraphs), 15):
        pages.append((i // 15 + 1, "\n".join(paragraphs[i:i + 15])))
    return pages


def read_file(file, name):
    if name.lower().endswith(".pdf"):
        return read_pdf(file)
    if name.lower().endswith(".docx"):
        return read_docx(file)
    raise ValueError("Only PDF and DOCX files are supported: " + name)


# ---------- the search index ----------

class DocIndex:
    def __init__(self):
        self.chunks = []        # each one: {"doc": ..., "page": ..., "text": ...}
        self.ready = False

    def add_document(self, name, pages):
        """pages = list of (page number, text)"""
        for page_number, text in pages:
            current, count = [], 0
            for sentence in split_sentences(text):
                current.append(sentence)
                count += len(sentence.split())
                if count >= CHUNK_WORDS:
                    self._save_chunk(name, page_number, current)
                    current, count = [], 0
            if current:
                self._save_chunk(name, page_number, current)
        self.ready = False

    def _save_chunk(self, name, page, sentences):
        self.chunks.append({"doc": name, "page": page, "text": " ".join(sentences)})

    def build(self):
        texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(texts)

        # numbers needed for BM25
        self.tokens = [tokenize(t) for t in texts]
        self.lengths = np.array([len(t) for t in self.tokens])
        self.avg_length = max(self.lengths.mean(), 1)
        self.doc_freq = Counter()
        for t in self.tokens:
            self.doc_freq.update(set(t))
        self.counts = [Counter(t) for t in self.tokens]
        self.ready = True

    def bm25(self, query_tokens):
        k1, b = 1.5, 0.75
        n = len(self.chunks)
        scores = np.zeros(n)
        for word in set(query_tokens):
            df = self.doc_freq.get(word, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i in range(n):
                tf = self.counts[i].get(word, 0)
                if tf:
                    scores[i] += idf * tf * (k1 + 1) / (
                        tf + k1 * (1 - b + b * self.lengths[i] / self.avg_length))
        return scores

    def search(self, query, k=3):
        """Returns the k best chunks, best first."""
        if not self.ready:
            self.build()
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        tfidf = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        keyword = self.bm25(query_tokens)

        # mix both scores (each divided by its best value so they are comparable)
        mixed = np.zeros(len(self.chunks))
        if tfidf.max() > 0:
            mixed += 0.5 * tfidf / tfidf.max()
        if keyword.max() > 0:
            mixed += 0.5 * keyword / keyword.max()

        results = []
        for i in np.argsort(-mixed)[:k]:
            chunk_words = set(self.tokens[i])
            found = sum(1 for w in set(query_tokens) if w in chunk_words)
            results.append({**self.chunks[i], "score": float(mixed[i]),
                            "similarity": float(tfidf[i]),
                            "match": found / len(set(query_tokens))})
        return results

    def answer(self, question, history=None):
        """history = list of earlier questions. Returns a dict with the
        answer text, the sources, and whether it was found."""
        query = question
        words = set(re.findall(r"[a-z]+", question.lower()))
        # "What about paternity?" -> add the earlier question for context
        if history and (len(tokenize(question)) <= 2 or words & FOLLOW_UP_WORDS):
            query = history[-1] + " " + question

        results = self.search(query, k=3)
        if not results or results[0]["match"] < MIN_MATCH or results[0]["similarity"] < MIN_SCORE:
            return {"found": False, "sources": [],
                    "text": "I could not find this in the uploaded documents."}

        # pick the sentences that contain the most question words
        query_words = set(tokenize(query))
        idf = dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_))
        candidates = []
        for rank, chunk in enumerate(results):
            if chunk["match"] < MIN_MATCH:
                continue
            for sentence in split_sentences(chunk["text"]):
                matched = query_words & set(tokenize(sentence))
                score = sum(idf.get(w, 1) for w in matched) - 0.3 * rank
                if matched:
                    candidates.append((score, rank, sentence, chunk))
        candidates.sort(key=lambda c: -c[0])
        best = candidates[:2]

        lines, sources = [], []
        for score, rank, sentence, chunk in best:
            lines.append(f"{sentence} [{chunk['doc']}, page {chunk['page']}]")
            source = {"doc": chunk["doc"], "page": chunk["page"], "text": chunk["text"]}
            if source not in sources:
                sources.append(source)
        return {"found": True, "text": "\n\n".join(lines), "sources": sources}


# ---------- sample documents (used for the demo and the test) ----------

SAMPLE_DOCS = {
    "HR_Policy.pdf": [
        "Annual leave: Employees get 24 days of paid annual leave every year. Leave must be requested at least 7 days in advance through the HR portal. Up to 10 unused days can be carried forward to the next year. Sick leave: Employees get 12 days of paid sick leave every year. A medical certificate is needed if sick leave lasts more than 2 days in a row.",
        "Working hours: Standard working hours are 9:30 am to 6:30 pm, Monday to Friday. Employees may work from home up to 2 days a week with manager approval. Overtime is paid at 1.5 times the normal hourly rate. Probation: New employees complete a probation of 6 months. The notice period after probation is 60 days.",
        "Maternity leave is 26 weeks with full pay. Paternity leave is 10 days. Performance reviews are held twice a year, in April and October. Salary revisions are decided after the October review.",
    ],
    "IT_Security.pdf": [
        "Passwords must be at least 12 characters long and changed every 90 days. Multi-factor authentication is mandatory for email and VPN. Passwords must never be shared with anyone.",
        "All laptops must use full disk encryption. Lost devices must be reported to the IT helpdesk within 2 hours. Installing new software needs approval from IT. USB drives are blocked by default.",
        "Report phishing emails to security@company.example. Backups run every night at 2 am and are kept for 30 days. Visitors must wear a badge at all times in the office.",
    ],
    "Travel_Policy.pdf": [
        "Flights: Economy class must be used for flights shorter than 6 hours. Business class is allowed for longer flights with director approval. Tickets should be booked at least 14 days in advance.",
        "Hotels: The limit is 6000 rupees per night in metro cities and 4000 rupees per night in other cities. The daily meal allowance is 1500 rupees.",
        "Expense claims must be submitted within 30 days of the trip with the original receipts. Reimbursement is paid within 10 working days. Use of a personal car is paid at 12 rupees per km.",
    ],
}

# (question, expected document, expected page)
TEST_QUESTIONS = [
    ("How many days of annual leave do employees get?", "HR_Policy.pdf", 1),
    ("How many unused leave days can be carried forward?", "HR_Policy.pdf", 1),
    ("When is a medical certificate needed?", "HR_Policy.pdf", 1),
    ("Can I work from home?", "HR_Policy.pdf", 2),
    ("What is the overtime rate?", "HR_Policy.pdf", 2),
    ("How long is the notice period?", "HR_Policy.pdf", 2),
    ("How long is maternity leave?", "HR_Policy.pdf", 3),
    ("How often are performance reviews held?", "HR_Policy.pdf", 3),
    ("How long should a password be?", "IT_Security.pdf", 1),
    ("What must be reported within 2 hours?", "IT_Security.pdf", 2),
    ("Where do I report a phishing email?", "IT_Security.pdf", 3),
    ("How long are backups kept?", "IT_Security.pdf", 3),
    ("Which flight class is allowed for long flights?", "Travel_Policy.pdf", 1),
    ("What is the hotel limit in metro cities?", "Travel_Policy.pdf", 2),
    ("Within how many days must expense claims be submitted?", "Travel_Policy.pdf", 3),
]

OUT_OF_SCOPE = [
    "What is the capital of France?",
    "How do I cook pasta?",
    "Who won the cricket world cup?",
    "What is the company stock price?",
    "Tell me the weather today",
]


def load_samples():
    index = DocIndex()
    for name, pages in SAMPLE_DOCS.items():
        index.add_document(name, list(enumerate(pages, start=1)))
    index.build()
    return index


def evaluate(index):
    top1 = top3 = 0
    times = []
    for question, doc, page in TEST_QUESTIONS:
        start = time.perf_counter()
        results = index.search(question, k=3)
        times.append(time.perf_counter() - start)
        hits = [(r["doc"], r["page"]) for r in results]
        top1 += hits[0] == (doc, page)
        top3 += (doc, page) in hits

    refused = sum(1 for q in OUT_OF_SCOPE if not index.answer(q)["found"])
    answered = sum(1 for q, d, p in TEST_QUESTIONS if index.answer(q)["found"])
    n = len(TEST_QUESTIONS)
    return {"top1": top1 / n, "top3": top3 / n, "answered": answered / n,
            "refused": refused / len(OUT_OF_SCOPE),
            "avg_ms": 1000 * sum(times) / len(times), "questions": n}


if __name__ == "__main__":
    index = load_samples()
    print("Chunks:", len(index.chunks))
    r = evaluate(index)
    print("Right page is the top result:", round(r["top1"] * 100), "%")
    print("Right page is in the top 3:", round(r["top3"] * 100), "%")
    print("Questions answered:", round(r["answered"] * 100), "%")
    print("Out-of-scope questions refused:", round(r["refused"] * 100), "%")
    print("Average search time:", round(r["avg_ms"], 1), "ms")
    print()
    print(index.answer("How long is maternity leave?")["text"])
