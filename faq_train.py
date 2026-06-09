import os
import pypdf
from pathlib import Path
import re
import chromadb
from chromadb.utils import embedding_functions
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


BASE_DIR = Path(__file__).resolve().parent.parent

FAQ_PDF = BASE_DIR / 'docs' / 'Acko_Insurance_FAQs.pdf'
# print(type(FAQ_PDF))

# ---- ChromaDB ----
FAQ_COLLECTION = 'acko_faqs'
EMBED_MODEL    = 'sentence-transformers/all-MiniLM-L6-v2'


# Extract text from all pages
reader = pypdf.PdfReader(str(FAQ_PDF))
raw_pages = []
for page in reader.pages:
    t = page.extract_text()
    if t:
        raw_pages.append(t)

raw_text = '\n'.join(raw_pages)
# print(f'PDF pages: {len(reader.pages)}')
# print(f'Characters extracted: {len(raw_text):,}')
# print()
# print('First 300 characters:')
# print(raw_text[:300])

# TRAINING -- Chunk into Q&A pairs

_NOISE = re.compile(
    r'(acko Frequently Asked Questions|AI-Generated Content|acko\.com|'
    r'Page \d+|Motor \| Health \| Claims|Supplementary Sections|'
    r'Insurance Reference Guide)',
    re.IGNORECASE
)

def clean_text(text):
    lines = [l for l in text.splitlines() if not _NOISE.search(l)]
    return '\n'.join(lines)


# The Q lines in the PDF start with "Q " followed by a question word
_Q_PATTERN = re.compile(
    r'(?m)^Q\s+(?:[A-Z][0-9]+\.\s+|'
    r'(?:What|How|Is|Are|Can|Does|Do|My|I |Should|Why|When|Who|'
    r'Which|Will|Where|Was|Has|Have|If))'
)

_SECTION_PATTERN = re.compile(r'SECTION\s+[A-Z]\s*[--]\s*(.+?)(?:\n|$)', re.IGNORECASE)


def chunk_faq(raw_text):
    text = clean_text(raw_text)
    positions = [m.start() for m in _Q_PATTERN.finditer(text)]
    # print(f'Q&A pairs found: {len(positions)}')

    chunks = []
    for idx, start in enumerate(positions):
        end   = positions[idx + 1] if idx + 1 < len(positions) else len(text)
        block = text[start:end].strip()
        lines = block.splitlines()

        q_lines, a_lines, in_answer = [], [], False
        for line in lines:
            s = line.strip()
            if not s:
                continue
            if not in_answer and re.match(r'^A\s+', s):
                in_answer = True
                a_lines.append(re.sub(r'^A\s+', '', s))
            elif in_answer:
                a_lines.append(s)
            else:
                q_lines.append(re.sub(r'^Q\s+', '', s))

        question = ' '.join(q_lines).strip()
        answer   = ' '.join(a_lines).strip()
        if not question or not answer or len(answer) < 30:
            continue

        # Find the nearest section header
        section = 'General'
        for m in _SECTION_PATTERN.finditer(text[:start]):
            section = m.group(1).strip()

        # Format exactly as train_faq.py formats it
        doc_text = (
            f'SECTION: {section}\n'
            f'QUESTION: {question}\n'
            f'ANSWER: {answer}'
        )
        chunks.append({'id': f'faq_{idx+1:04d}', 'text': doc_text,
                       'section': section, 'question': question})

    return chunks


faq_chunks = chunk_faq(raw_text)
# print(f'Valid chunks after filtering: {len(faq_chunks)}')
# print()
# print('First 3 chunks:')
# for c in faq_chunks[:3]:
#     print(f'  [{c["id"]}] [{c["section"]}]')
#     print(f'  Q: {c["question"][:80]}')
#     print(f'  A: {c["text"][:500]}')
#     print()


# STEP 3: TRAINING -- Build the ChromaDB vector store

CHROMA_PATH = BASE_DIR / "chroma_db"

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL   # 'sentence-transformers/all-MiniLM-L6-v2'
)

# # Delete existing collection and rebuild (same behaviour as train_faq.py)
# try:
#     chroma_client.delete_collection(FAQ_COLLECTION)
#     print('Old FAQ collection deleted.')
# except Exception:
#     pass

# faq_collection = chroma_client.create_collection(
#     name=FAQ_COLLECTION,
#     embedding_function=embed_fn,
#     metadata={'hnsw:space': 'cosine'},
# )

# Add all Q&A chunks
# This is the step that takes a few minutes -- embedding 300+ texts
# faq_collection.add(
#     ids=[c['id'] for c in faq_chunks],
#     documents=[c['text'] for c in faq_chunks],
#     metadatas=[{'section': c['section'], 'question': c['question'][:200]} for c in faq_chunks],
# )

# print(f'FAQ vector store ready.')
# print(f'Collection: {FAQ_COLLECTION}')
# print(f'Documents : {faq_collection.count()}')
# print(f'Stored at : {CHROMA_PATH}')


# ============================================================
# L2 STEP 4: INFERENCE -- Answer FAQ questions
# ============================================================
#
# This mirrors _answer_from_faq() and _stream_faq() in main.py.
# The prompt uses 'Use ONLY the FAQ content below' to keep
# the answer grounded in the actual ACKO documents.

# print(chroma_client.list_collections())

# ============================================================
# IMPORTS AND GEMINI SETUP (VS CODE)
# ============================================================



warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# LOAD .env FILE
# ------------------------------------------------------------

load_dotenv()

# ------------------------------------------------------------
# GET GEMINI API KEY
# ------------------------------------------------------------

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

if not GEMINI_API_KEY:
    raise ValueError(
        'GEMINI_API_KEY not found. Check your .env file.'
    )

# ------------------------------------------------------------
# CONFIGURE GEMINI
# ------------------------------------------------------------

genai.configure(
    api_key=GEMINI_API_KEY
)
# for m in genai.list_models():
#     print(m.name)
# ------------------------------------------------------------
# LOAD GEMINI MODEL
# ------------------------------------------------------------

gemini = genai.GenerativeModel(
    'models/gemini-2.5-flash'
)

faq_collection = chroma_client.get_collection(
    name='acko_faqs',
    embedding_function=embed_fn
)


def document_rag(question, n_results=3):
    # print(f'Question: {question}')
    # print('-' * 50)

    # Step 1: Find the most relevant FAQ chunks
    results = faq_collection.query(query_texts=[question], n_results=n_results)
    retrieved_docs  = results['documents'][0]
    retrieved_ids   = results['ids'][0]
    retrieved_metas = results['metadatas'][0]

    # print(f'Retrieved {len(retrieved_docs)} chunks:')
    # for i, (doc_id, meta) in enumerate(zip(retrieved_ids, retrieved_metas)):
    #     print(f'  [{i+1}] {doc_id} | Section: {meta["section"]}')
    #     print(f'       Q: {meta["question"][:70]}')
    # print()

    # Step 2: Build context and ask Gemini to answer
    # Exact same prompt as _answer_from_faq / _stream_faq in main.py
    context = '\n\n---\n\n'.join(retrieved_docs)
    prompt = (
        'You are an ACKO Insurance support assistant. '
        'Use ONLY the FAQ content below to answer the question. '
        'Be concise and accurate. If the answer is not in the FAQ, say so.\n\n'
        f'FAQ Context:\n{context}\n\n'
        f'Question: {question}\n\nAnswer:'
    )
    answer = gemini.generate_content(prompt).text.strip()

    # print('Answer:')
    # print(answer)
    return answer


# print('=' * 60)
# document_rag('What is IDV and how does depreciation affect it?')





