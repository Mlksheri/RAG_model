"""
basic_rag.py — Naive Vector RAG Pipeline
=========================================
Approach: Load documents → fixed-size chunking → embed → store in FAISS →
retrieve top-k by cosine similarity → generate answer with LLM.

"""

import os
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
TOP_K = 4
LLM_MODEL = "gpt-4o-mini"

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int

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

def chunk_document(text: str, source: str, chunk_size: int = CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Split text into word-based overlapping chunks."""
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        if chunk_text.strip():
            chunks.append(Chunk(text=chunk_text, source=source, chunk_id=chunk_id))
            chunk_id += 1
        start += chunk_size - overlap
        if start >= len(words):
            break

    return chunks


def process_all_documents(docs: dict) -> List[Chunk]:
    """Process every document into chunks."""
    all_chunks = []
    for source, text in docs.items():
        doc_chunks = chunk_document(text, source)
        all_chunks.extend(doc_chunks)
        print(f"  {source}: {len(doc_chunks)} chunks")
    return all_chunks

class VectorIndex:
    """FAISS-based vector index with metadata storage."""

    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        print(f"Loading embedding model: {embed_model_name}")
        self.embed_model = SentenceTransformer(embed_model_name)
        self.index = None
        self.chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]):
        """Embed all chunks and build FAISS index."""
        self.chunks = chunks
        texts = [c.text for c in chunks]

        print(f"Embedding {len(texts)} chunks...")
        embeddings = self.embed_model.encode(texts, show_progress_bar=True,
                                             normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print(f"FAISS index built: {self.index.ntotal} vectors, {dim} dims")

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[Chunk, float]]:
        """Return top-k chunks with similarity scores."""
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        q_emb = self.embed_model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")

        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        return results
def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]],
                    api_key: str = None) -> str:
    """Build a prompt from retrieved chunks and call the LLM."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY environment variable or pass api_key.")

    client = OpenAI(api_key=api_key)

    context_parts = []
    for i, (chunk, score) in enumerate(retrieved, 1):
        context_parts.append(
            f"[Source {i}: {chunk.source} | relevance={score:.3f}]\n{chunk.text}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't have enough information to answer that."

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
    print("BASIC RAG PIPELINE (Naive Vector RAG)")
    print("=" * 60)

    print("\n[1] Processing documents...")
    chunks = process_all_documents(DOCUMENTS)
    print(f"Total chunks: {len(chunks)}")

    print("\n[2] Building vector index...")
    index = VectorIndex()
    index.build(chunks)

    query = "What is Einstein known for and when did he win the Nobel Prize?"
    print(f"\n[3] Query: {query}")

    retrieved = index.search(query, top_k=TOP_K)
    print(f"\n    Retrieved {len(retrieved)} chunks:")
    for chunk, score in retrieved:
        preview = chunk.text[:100].replace("\n", " ")
        print(f"      • {chunk.source} [chunk {chunk.chunk_id}] score={score:.3f}")
        print(f"        \"{preview}...\"")

    print("\n[4] Generating answer...")
    try:
        answer = generate_answer(query, retrieved)
        print(f"\n{'─' * 50}")
        print("ANSWER:")
        print(answer)
        print("─" * 50)
    except ValueError as e:
        print(f"\n[LLM skipped] {e}")
        print("Retrieved context preview:")
        for chunk, score in retrieved:
            print(f"\n--- {chunk.source} (score: {score:.3f}) ---")
            print(chunk.text[:300])


if __name__ == "__main__":
    main()