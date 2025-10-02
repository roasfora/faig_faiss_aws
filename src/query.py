import os, json, numpy as np, faiss
from dotenv import load_dotenv
from bedrock_clients import bedrock_runtime

load_dotenv()

# env vars
EMBED_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
TEXT_ID  = os.getenv("BEDROCK_TEXT_MODEL_ID",  "amazon.titan-text-lite-v1")

# paths to your new index + meta files
INDEX_PATH = "data_simple/index.faiss"
META_PATH  = "data_simple/meta.jsonl"
CHUNKS_PATH= "data_simple/chunks.jsonl"

def embed(text: str):
    """Call Titan Embeddings to vectorize a text."""
    payload = {"inputText": text}
    resp = bedrock_runtime.invoke_model(modelId=EMBED_ID, body=json.dumps(payload))
    out = json.loads(resp["body"].read())
    return out["embedding"]

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def search(question, k=5):
    """Retrieve top-k chunks from FAISS index for the question."""
    qv = np.array([embed(question)], dtype="float32")
    faiss.normalize_L2(qv)

    index = faiss.read_index(INDEX_PATH)
    D, I = index.search(qv, k)

    metas  = list(load_jsonl(META_PATH))
    chunks = [rec["text"] for rec in load_jsonl(CHUNKS_PATH)]

    hits = []
    for rank, idx in enumerate(I[0]):
        m = metas[idx]
        hits.append({
            "rank": rank+1,
            "score": float(D[0][rank]),
            "chunk": chunks[idx],
            "source": m["source"],
            "page": m["page"]
        })
    return hits

def build_prompt(question, hits):
    """Assemble RAG prompt with context + user question."""
    parts = []
    for h in hits:
        snippet = h["chunk"].replace("\n", " ")[:800]
        parts.append(f"[{h['source']} | page {h['page']}] {snippet}")
    context = "\n\n".join(parts)

    return f"""You are a helpful assistant. Use ONLY the context below.
If the answer is not in the context, say you don't know.

Question:
{question}

Context:
{context}

Return a concise answer, then list bullet citations with S3 path and page numbers.
"""

def generate(prompt):
    """Call Titan Text Lite to generate grounded answer."""
    payload = {
        "inputText": prompt,
        "textGenerationConfig": {"maxTokenCount": 600, "temperature": 0.2, "topP": 0.9}
    }
    resp = bedrock_runtime.invoke_model(modelId=TEXT_ID, body=json.dumps(payload))
    out = json.loads(resp["body"].read())
    return out["results"][0]["outputText"]

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Is there any investment on Artificial Intelligence?"
    hits = search(q, k=5)
    prompt = build_prompt(q, hits)
    ans = generate(prompt)

    print("\n=== ANSWER ===\n")
    print(ans)

    print("\n=== TOP HITS ===")
    for h in hits:
        print(f"- score {h['score']:.4f} | {h['source']} | page {h['page']}")
