# build_index.py
import os
import io
import json
import time
from pathlib import Path

import numpy as np
import faiss

# Optional fast extractor
try:
    import fitz  # PyMuPDF
    HAVE_FITZ = True
except Exception:
    HAVE_FITZ = False

import boto3
from botocore.config import Config
from dotenv import load_dotenv, find_dotenv

# -----------------------
# Load environment
# -----------------------
load_dotenv(find_dotenv(), override=True)

BUCKET = os.getenv("S3_BUCKET")
PREFIX = os.getenv("S3_PREFIX", "")              # e.g., "vw-annual-report/"
S3_KEY = os.getenv("S3_KEY")                     # optional: set to process a specific PDF key

PROFILE = os.getenv("AWS_PROFILE")               # e.g., "bedrock-dev"
REGION  = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"

EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")

# Chunking
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "3000"))
OVERLAP         = int(os.getenv("OVERLAP", "100"))
MIN_CHUNK       = int(os.getenv("MIN_CHUNK", "250"))
MIN_PAGE_CHARS  = int(os.getenv("MIN_PAGE_CHARS", "400"))

# Output
OUT_DIR     = Path(os.getenv("OUT_DIR", "data_simple"))
INDEX_PATH  = OUT_DIR / "index.faiss"
META_PATH   = OUT_DIR / "meta.jsonl"
CHUNKS_PATH = OUT_DIR / "chunks.jsonl"

# Progress
PROGRESS_EVERY_PAGES = int(os.getenv("PROGRESS_EVERY_PAGES", "5"))

# -----------------------
# AWS session/clients
# -----------------------
if not BUCKET:
    raise RuntimeError("S3_BUCKET is required in your environment (.env)")

if PROFILE:
    session = boto3.session.Session(profile_name=PROFILE, region_name=REGION)
else:
    session = boto3.session.Session(region_name=REGION)

s3 = session.client("s3")
bedrock_runtime = session.client(
    "bedrock-runtime",
    config=Config(retries={"max_attempts": 8, "mode": "standard"})
)

print(f"[init] profile={PROFILE or 'default'} region={REGION} bucket={BUCKET}")

# -----------------------
# Helpers
# -----------------------
def list_first_pdf(bucket: str, prefix: str):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            k = obj["Key"]
            if k.lower().endswith(".pdf"):
                return k
    return None

def get_pdf_bytes(bucket: str, key: str) -> bytes:
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()

def count_pages(pdf_bytes: bytes) -> int:
    if HAVE_FITZ:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        n = len(doc)
        doc.close()
        return n
    else:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return len(reader.pages)

def extract_pages(pdf_bytes: bytes):
    """
    Yield (page_number, text). Uses PyMuPDF if available, else pypdf.
    Collapses whitespace to keep chunks compact.
    """
    if HAVE_FITZ:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i, page in enumerate(doc, start=1):
            try:
                text = page.get_text("text") or ""
            except Exception:
                text = ""
            yield i, " ".join(text.split())
        doc.close()
    else:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            yield i, " ".join(text.split())

def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=OVERLAP, min_len=MIN_CHUNK):
    text = (text or "").strip()
    if len(text) < min_len:
        return
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end]
        if len(chunk) >= min_len:
            yield chunk
        if end == n:
            break
        start = max(0, end - overlap)

def embed_text(text: str):
    payload = {"inputText": text}
    resp = bedrock_runtime.invoke_model(modelId=EMBED_MODEL_ID, body=json.dumps(payload))
    out = json.loads(resp["body"].read())
    return out["embedding"]

def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"

# -----------------------
# Main
# -----------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in (INDEX_PATH, META_PATH, CHUNKS_PATH):
        if p.exists():
            p.unlink()

    key = S3_KEY
    if not key:
        key = list_first_pdf(BUCKET, PREFIX)
        if not key:
            raise RuntimeError("No PDFs found. Set S3_KEY or ensure S3_PREFIX contains PDFs.")
        print(f"[select] S3_KEY not provided. Using first PDF under prefix: {key}")
    else:
        print(f"[select] Using S3_KEY from env: {key}")

    print(f"[fetch] s3://{BUCKET}/{key}")
    pdf_bytes = get_pdf_bytes(BUCKET, key)

    total_pages = count_pages(pdf_bytes)
    print(f"[info] Total pages: {total_pages}")

    start_time = time.time()
    processed_pages = 0
    total_chunks = 0

    vectors = []
    metas   = []
    texts   = []

    with open(META_PATH, "w", encoding="utf-8") as meta_f, \
         open(CHUNKS_PATH, "w", encoding="utf-8") as chunks_f:

        for page_num, page_text in extract_pages(pdf_bytes):
            processed_pages += 1

            if len(page_text) >= MIN_PAGE_CHARS:
                for ch in chunk_text(page_text):
                    emb = embed_text(ch)
                    vectors.append(emb)
                    metas.append({
                        "source": f"s3://{BUCKET}/{key}",
                        "page": page_num,
                        "topic": "Volkswagen Financial Annual Results"
                    })
                    texts.append(ch)
                    total_chunks += 1

            if processed_pages % PROGRESS_EVERY_PAGES == 0 or processed_pages == total_pages:
                elapsed = time.time() - start_time
                pct = (processed_pages / max(1, total_pages)) * 100.0
                pages_per_sec = processed_pages / max(0.001, elapsed)
                remaining_pages = max(0, total_pages - processed_pages)
                eta_sec = remaining_pages / max(0.001, pages_per_sec)
                print(
                    f"[progress] {pct:5.1f}% | pages {processed_pages}/{total_pages} "
                    f"| chunks {total_chunks} | elapsed {fmt_duration(elapsed)} "
                    f"| eta ~ {fmt_duration(eta_sec)}"
                )

        # Write JSONL outputs
        meta_f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in metas)
        chunks_f.writelines(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts)

    if not vectors:
        print("[done] No text or no chunks extracted.")
        return

    mat = np.array(vectors, dtype="float32")
    faiss.normalize_L2(mat)

    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    faiss.write_index(index, str(INDEX_PATH))

    elapsed = time.time() - start_time
    print("[done] Index build complete.")
    print(f"S3 object: s3://{BUCKET}/{key}")
    print(f"Pages scanned: {processed_pages}/{total_pages}")
    print(f"Chunks embedded: {total_chunks}")
    print(f"Elapsed: {fmt_duration(elapsed)}")
    print(f"FAISS index: {INDEX_PATH}")
    print(f"Metadata: {META_PATH}")
    print(f"Chunks:   {CHUNKS_PATH}")

if __name__ == "__main__":
    main()
