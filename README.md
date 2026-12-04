# DocuMind

DocuMind is a document question-answering assistant. You upload PDF or Word files, ask questions in a chat, and it answers using only the text in those files, with the document name and page number for every answer. If the answer is not in the documents, it says so.

live demo:https://documind-w47vj8ldpp7xpcgxsnmqbh.streamlit.app/
## What it does
- Reads PDF and DOCX files (several at once)
- Cuts each page into small chunks, so page numbers stay exact
- Finds the best chunks with TF-IDF and BM25 scores combined (hybrid search)
- Answers with the best matching sentences copied from the documents, so it never makes up text
- Refuses questions the documents cannot answer
- Remembers the previous question, so "What about paternity?" works after a leave question
- Streamlit chat app with a sources box under each answer
- Works fully offline, no API key

## How to run
```
pip install -r requirements.txt
python rag.py            # quick test on the built-in sample documents
streamlit run app.py
```
In the app, upload your own files, or click "Use sample documents".

## Files
- `rag.py` - file reading, chunking, search, answering, sample documents and test
- `app.py` - Streamlit chat app
- `requirements.txt` - required libraries

## Results
Tested on 3 small sample documents (9 pages) written for this project.

| Test | Result |
|---|---|
| 15 questions using the document's own words, right page is top result | 100% |
| Out-of-scope questions refused (5 questions) | 5 of 5 |
| 8 reworded questions (for example "vacation" instead of "leave"), right page in top 3 | 7 of 8 |
| Same 8 questions answered instead of refused | 3 of 8 |
| Search time | under 1 ms |

The documents and questions are small and written by the same author, so the first number is optimistic. When a question uses different words from the document, the system often refuses. That is the safe failure, but it means it can miss answers.

## Limits and future improvements
- Search is keyword based, not meaning based, so it does not know that "vacation" and "leave" are related
- Answers are copied sentences, not written replies, and it cannot combine facts from different pages
- Scanned PDFs (images) have no text and are not supported
- Word files have no real pages, so every 15 paragraphs is counted as one section
- Next steps: sentence embeddings (all-MiniLM-L6-v2) with FAISS, re-ranking, an LLM (Gemini, or a local model through Ollama) to write answers from the retrieved text, OCR for scanned files
