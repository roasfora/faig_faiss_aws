# RAG FAISS Example with AWS Bedrock

This repository contains a simple **Retrieve-Augment-Generate (RAG)** pipeline built on **Amazon Bedrock**.  
It demonstrates how to:

- Ingest PDFs from **Amazon S3**
- Chunk and embed them with **Amazon Titan Embeddings**
- Store vectors locally with **FAISS**
- Run natural language queries against the index
- Generate answers using **Amazon Titan Text Lite**
- (Optional) Replace FAISS with a managed **Knowledge Base** in Bedrock

---

## 🛠️ Project Structure

```
rag_faiss_example/
├─ src/
│  ├─ build_index.py      # Extracts text from PDFs in S3, chunks, embeds, saves FAISS index
│  ├─ query.py            # Query the FAISS index + call Bedrock LLM
│  ├─ kb_query.py         # Query a Bedrock Knowledge Base (optional)
│  ├─ utils_bedrock.py    # Helpers to connect to Bedrock Runtime
│  ├─ bedrock_clients.py  # Boto3 session/clients setup
│  └─ data/               # Generated FAISS index + metadata
├─ .env.example           # Example env vars (do NOT commit secrets)
├─ .gitignore
└─ README.md
```

---

## ⚙️ Setup

1. Clone the repo:
   ```bash
   git clone git@github.com:roasfora/rag_faiss_example.git
   cd rag_faiss_example
   ```

2. Create a Python virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .\.venv\Scripts\activate    # Windows PowerShell
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and configure:
   ```ini
   AWS_PROFILE=bedrock-dev
   AWS_REGION=us-east-1
   S3_BUCKET=your-s3-bucket
   S3_PREFIX=raw-docs/
   BEDROCK_EMBED_MODEL_ID=amazon.titan-embed-text-v2:0
   BEDROCK_TEXT_MODEL_ID=amazon.titan-text-lite-v1
   ```

---

## 📥 Ingest Documents

1. Upload your PDFs to S3:
   ```bash
   aws s3 cp ./doc/Y_2024_e.pdf s3://your-s3-bucket/raw-docs/
   ```

2. Build the FAISS index:
   ```bash
   cd src
   python build_index.py
   ```

This will create:
- `data/index.faiss` – FAISS vector index
- `data/meta.json` – metadata with sources and page numbers

---

## 🔎 Query the Index

```bash
cd src
python query.py "What were Volkswagen's financial results in the last quarter?"
```

Expected output:
```
=== ANSWER ===
Volkswagen reported ...

=== TOP HITS ===
- score 0.87 | s3://your-bucket/raw-docs/Y_2024_e.pdf | page 210
- ...
```

---

## 🌐 (Optional) Knowledge Base Mode

If you prefer **all-Bedrock**, create a Knowledge Base in the AWS Console, ingest your docs, and query it with:

```bash
cd src
python kb_query.py "What were Volkswagen's financial results in the last quarter?"
```

This uses `bedrock-agent-runtime.retrieve_and_generate`.

---

## 💰 Costs

- **FAISS mode:** you only pay for embedding + generation calls. (Storage is local, free.)  
- **KB mode:** you also pay for Bedrock-managed vector store storage + sync jobs.  

Use FAISS for **low-cost prototyping**, KB for **production-ready managed retrieval**.

---

## 📝 TODO

- Add Streamlit UI (`streamlit run app.py`)
- Compare FAISS vs KB side by side
- Add Guardrails for safe responses
