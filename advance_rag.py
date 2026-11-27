"""
advanced_rag.py — Advanced RAG Pipeline
========================================
Approach: Load documents → semantic chunking → embed → hybrid index (FAISS + BM25)
→ query transformation (HyDE) → hybrid retrieval → cross-encoder re-ranking → generate.

"""

import os
import re
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass, field

from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from rank_bm25 import BM25Okapi
from openai import OpenAI

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 180
CHUNK_OVERLAP = 35
RETRIEVE_K = 8
FINAL_K = 4
LLM_MODEL = "gpt-4o-mini"

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    tokens: List[str] = field(default_factory=list)

DOCUMENTS = {
    "einstein.txt": """
Albert Einstein was a German-born theoretical physicist, widely acknowledged to be one of the greatest
and most influential physicists of all time. Einstein is best known for developing the theory of relativity,
but he also made important contributions to the development of the theory of quantum mechanics.
Relativity and quantum mechanics are together the two pillars of modern physics.

Einstein was born in the German Empire on 14 March 1879. He moved to Switzerland in 1895 and enrolled
at the Swiss Federal Polytechnic in Zurich. In 1905, sometimes described as his "annus mirabilis"
(miraculous year), he published four groundbreaking papers. These outlined the theory of the photoelectric
effect, explained Brownian motion, introduced special relativity, and demonstrated mass-energy equivalence
with the famous equation E = mc².

He received the 1921 Nobel Prize in Physics "for his services to theoretical physics, and especially for his
discovery of the law of the photoelectric effect." In 1933, while Einstein was visiting the United States,
Adolf Hitler came to power. Einstein did not return to Germany, where he had been a professor. He settled
in the United States and became an American citizen in 1940.
""",

    "curie.txt": """
Marie Curie was a Polish and naturalized-French physicist and chemist who conducted pioneering research
on radioactivity. She was the first woman to win a Nobel Prize, the first person to win a Nobel Prize twice,
and the only person to win a Nobel Prize in two different scientific fields.

She was born Maria Salomea Skłodowska in Warsaw, then part of the Kingdom of Poland, on 7 November 1867.
She moved to Paris in 1891 to study at the University of Paris, where she earned her higher degrees and
conducted her subsequent scientific work. She shared the 1903 Nobel Prize in Physics with her husband
Pierre Curie and with physicist Henri Becquerel.

Her achievements included the development of the theory of radioactivity (a term that she coined), techniques
for isolating radioactive isotopes, and the discovery of two elements, polonium and radium. Under her direction,
the world's first studies were conducted into the treatment of neoplasms using radioactive isotopes. She founded
the Curie Institute in Paris in 1920, and the Curie Institute in Warsaw in 1932; both remain major medical
research centers today.
""",

    "newton.txt": """
Sir Isaac Newton was an English mathematician, physicist, astronomer, alchemist, theologian, and author.
He was a key figure in the Scientific Revolution and the Enlightenment that followed. His book Philosophiæ
Naturalis Principia Mathematica (Mathematical Principles of Natural Philosophy), first published in 1687,
achieved the first great unification of the laws of motion and universal gravitation.

Newton built the first practical reflecting telescope and developed a sophisticated theory of colour based
on the observation that a prism decomposes white light into the many colours of the visible spectrum.
He formulated an empirical law of cooling, studied the speed of sound, and introduced the notion of a
Newtonian fluid. He was also a mathematician of the first rank, sharing credit with German mathematician
Gottfried Wilhelm Leibniz for developing infinitesimal calculus.

Newton was born in Woolsthorpe-by-Colsterworth, Lincolnshire, on 25 December 1642 (Julian calendar).
He was educated at The King's School in Grantham and Trinity College, Cambridge. His work on universal
gravitation, published in 1687, explained the motions of the planets and established classical mechanics.
""",

    "darwin.txt": """
Charles Robert Darwin was an English naturalist, geologist, and biologist, widely known for contributing
to the science of evolution. His proposition that all species of life have descended from a common ancestor
is now considered a fundamental concept in science. In a joint publication with Alfred Russel Wallace,
he introduced his scientific theory that this branching pattern of evolution resulted from a process that
he called natural selection, in which the struggle for existence has a similar effect to the artificial
selection involved in selective breeding.

Darwin has been described as one of the most influential figures in human history. He published his theory
of evolution with compelling evidence in his 1859 book On the Origin of Species. By the 1870s, the scientific
community and much of the general public had accepted evolution as a fact.

Darwin was born in Shrewsbury, Shropshire, on 12 February 1809. He was the fifth of six children of wealthy
society doctor Robert Darwin. He studied at the University of Edinburgh and then at Christ's College, Cambridge.
His five-year voyage on HMS Beagle established him as an eminent geologist whose observations and theories
supported Charles Lyell's uniformitarian ideas.
"""
}

def tokenize_for_bm25(text: str) -> List[str]:
    """Lowercase word tokens for BM25."""
    return re.findall(r'\b\w+\b', text.lower())


def chunk_document_semantic(text: str, source: str,
                            chunk_size: int = CHUNK_SIZE,
                            overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Split on sentence boundaries to avoid cutting mid-sentence."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_words = []
    chunk_id = 0

    for sent in sentences:
        sent_words = sent.split()
        if len(current_words) + len(sent_words) > chunk_size and current_words:
            chunk_text = " ".join(current_words)
            tokens = tokenize_for_bm25(chunk_text)
            chunks.append(Chunk(text=chunk_text, source=source,
                                chunk_id=chunk_id, tokens=tokens))
            chunk_id += 1
            current_words = current_words[-overlap:] if overlap > 0 else []
        current_words.extend(sent_words)

    if current_words:
        chunk_text = " ".join(current_words)
        tokens = tokenize_for_bm25(chunk_text)
        chunks.append(Chunk(text=chunk_text, source=source,
                            chunk_id=chunk_id, tokens=tokens))

    return chunks


def process_all_documents(docs: dict) -> List[Chunk]:
    all_chunks = []
    for source, text in docs.items():
        doc_chunks = chunk_document_semantic(text, source)
        all_chunks.extend(doc_chunks)
        print(f"  {source}: {len(doc_chunks)} chunks")
    return all_chunks

class HybridIndex:
    """Combines dense FAISS retrieval with sparse BM25 retrieval."""

    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        print(f"Loading embedding model: {embed_model_name}")
        self.embed_model = SentenceTransformer(embed_model_name)
        self.dense_index = None
        self.bm25 = None
        self.chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks

        texts = [c.text for c in chunks]
        print(f"Embedding {len(texts)} chunks for dense index...")
        embeddings = self.embed_model.encode(texts, show_progress_bar=True,
                                             normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.dense_index = faiss.IndexFlatIP(dim)
        self.dense_index.add(embeddings)

        print("Building BM25 sparse index...")
        corpus_tokens = [c.tokens for c in chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        print(f"Hybrid index ready: {len(chunks)} chunks")

    def dense_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        q_emb = self.embed_model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")
        scores, indices = self.dense_index.search(q_emb, k)
        return list(zip(indices[0].tolist(), scores[0].tolist()))

    def sparse_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top_indices]

    def hybrid_search(self, query: str, k: int = RETRIEVE_K,
                      alpha: float = 0.5) -> List[Tuple[Chunk, float]]:
        """Reciprocal Rank Fusion combining dense and sparse results."""
        dense_results = self.dense_search(query, k * 2)
        sparse_results = self.sparse_search(query, k * 2)

        rrf_scores: Dict[int, float] = {}
        K_CONST = 60

        for rank, (idx, _) in enumerate(dense_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + alpha / (K_CONST + rank + 1)

        for rank, (idx, _) in enumerate(sparse_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + (1 - alpha) / (K_CONST + rank + 1)

        sorted_indices = sorted(rrf_scores.keys(),
                                key=lambda i: rrf_scores[i], reverse=True)

        results = []
        for idx in sorted_indices[:k]:
            results.append((self.chunks[idx], rrf_scores[idx]))

        return results

class QueryTransformer:
    """HyDE: generate a hypothetical answer document, embed that instead."""

    def __init__(self, client: OpenAI, model: str = LLM_MODEL):
        self.client = client
        self.model = model

    def hyde(self, question: str) -> str:
        prompt = f"""Write a short, factual paragraph that would answer this question.
Do not add disclaimers or meta-commentary. Just write the content.

Question: {question}

Paragraph:"""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  [HyDE failed, falling back to original query: {e}]")
            return question

class Reranker:
    """Cross-encoder scores (query, chunk) pairs directly."""

    def __init__(self, model_name: str = RERANKER_MODEL):
        print(f"Loading re-ranker: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Tuple[Chunk, float]],
               top_k: int = FINAL_K) -> List[Tuple[Chunk, float]]:
        if not candidates:
            return []

        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.model.predict(pairs)

        scored = list(zip([c for c, _ in candidates], scores.tolist()))
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]],
                    api_key: str = None) -> str:
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY environment variable or pass api_key.")

    client = OpenAI(api_key=api_key)

    context_parts = []
    for i, (chunk, score) in enumerate(retrieved, 1):
        context_parts.append(
            f"[Source {i}: {chunk.source} | rerank_score={score:.3f}]\n{chunk.text}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""Answer the question using ONLY the provided context.
Cite which source(s) you used. If the context is insufficient, say so.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return response.choices[0].message.content

def main():
    print("=" * 60)
    print("ADVANCED RAG PIPELINE (HyDE + Hybrid + Re-rank)")
    print("=" * 60)

    print("\n[1] Processing documents with semantic chunking...")
    chunks = process_all_documents(DOCUMENTS)
    print(f"Total chunks: {len(chunks)}")

    print("\n[2] Building hybrid index (FAISS + BM25)...")
    index = HybridIndex()
    index.build(chunks)

    api_key = os.environ.get("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key) if api_key else None

    query = "Which scientist discovered radioactivity and what elements did they find?"
    print(f"\n[3] Original query: {query}")

    if client:
        print("\n    Applying HyDE query transformation...")
        transformer = QueryTransformer(client)
        hyde_query = transformer.hyde(query)
        print(f"    HyDE query: \"{hyde_query[:120]}...\"")
        search_query = hyde_query
    else:
        print("    [No API key — skipping HyDE, using raw query]")
        search_query = query

    print(f"\n[4] Hybrid retrieval (retrieving {RETRIEVE_K} candidates)...")
    candidates = index.hybrid_search(search_query, k=RETRIEVE_K)
    print(f"    Retrieved {len(candidates)} candidates:")
    for chunk, score in candidates[:4]:
        preview = chunk.text[:80].replace("\n", " ")
        print(f"      • {chunk.source} [chunk {chunk.chunk_id}] rrf={score:.4f}")
        print(f"        \"{preview}...\"")

    print("\n[5] Cross-encoder re-ranking...")
    reranker = Reranker()
    final = reranker.rerank(query, candidates, top_k=FINAL_K)
    print(f"    Top {len(final)} after re-ranking:")
    for chunk, score in final:
        preview = chunk.text[:80].replace("\n", " ")
        print(f"      • {chunk.source} [chunk {chunk.chunk_id}] score={score:.4f}")
        print(f"        \"{preview}...\"")

    print("\n[6] Generating answer...")
    try:
        answer = generate_answer(query, final)
        print(f"\n{'─' * 50}")
        print("ANSWER:")
        print(answer)
        print("─" * 50)
    except ValueError as e:
        print(f"\n[LLM skipped] {e}")
        print("Re-ranked context preview:")
        for chunk, score in final:
            print(f"\n--- {chunk.source} (score: {score:.4f}) ---")
            print(chunk.text[:350])


if __name__ == "__main__":
    main()