import os
import torch
import json
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer, CrossEncoder
from pydantic import BaseModel, Field, ConfigDict

torch.set_num_threads(1)

app = FastAPI(title="OpenAI-Compatible Local Embedding & Re-ranking Service")

# --- Model Initializations ---
BI_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-distilroberta-v1")
CROSS_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/quora-distilroberta-base")

bi_encoder = SentenceTransformer(BI_MODEL_NAME, trust_remote_code=True)
cross_encoder = CrossEncoder(CROSS_MODEL_NAME)

# Inspect actual loaded model names from the initialized objects
loaded_bi_name = getattr(bi_encoder[0].auto_model.config, "_name_or_path", "unknown")
loaded_cross_name = getattr(cross_encoder.model.config, "_name_or_path", "unknown")

# Resolve label indices dynamically at startup
label2id = getattr(cross_encoder.model.config, "label2id", {})
# Normalize keys to lowercase for safe lookup (defaulting to DeBERTa-v3 standard: 0=contradiction, 1=entailment)
norm_labels = {k.lower(): v for k, v in label2id.items()}
CONTRA_IDX = norm_labels.get("contradiction", 0)
ENTAIL_IDX = norm_labels.get("entailment", 1)

print("=" * 60, flush=True)
print(f"Bi-Encoder Loaded   : {loaded_bi_name}", flush=True)
print(f"Cross-Encoder Loaded: {loaded_cross_name}", flush=True)
print(f"Cross-Encoder Arch  : {cross_encoder.model.config.architectures}", flush=True)
print(f"Label Mapping       : {label2id} (Entail={ENTAIL_IDX}, Contra={CONTRA_IDX})", flush=True)
print("=" * 60, flush=True)

# --- 1. Schemas with Extra Safeguards ---
class OpenAIEmbeddingRequest(BaseModel):
    # Ignores encoding_format, etc.
    model_config = ConfigDict(extra="ignore")
    input: list[str] | str
    model: str = "local-bi-encoder"

class EmbeddingObject(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int

class OpenAIEmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingObject]
    model: str
    usage: dict = Field(
        default_factory=lambda: {"prompt_tokens": 0, "total_tokens": 0})

class OpenAIRerankRequest(BaseModel):
    # Ignores top_n, metadata flags, etc.
    model_config = ConfigDict(extra="ignore")
    query: str
    # Defensive design: handles a single string or a list
    documents: list[str] | str
    model: str = "local-cross-encoder"

class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: str | None = None

class OpenAIRerankResponse(BaseModel):
    object: str = "list"
    data: list[RerankResult]
    model: str

# --- 2. Custom Debug Interceptor ---
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError):
    body = await request.body()
    try:
        decoded_body = json.loads(body.decode("utf-8"))
    except Exception:
        decoded_body = body.decode("utf-8")

    print("\n" + "!" * 60)
    print("FastAPI VALIDATION ERROR INTERCEPTED")
    print(f"Route: {request.url.path} | Method: {request.method}")
    print("-" * 60)
    print("PAYLOAD RECEIVED:")
    print(json.dumps(decoded_body, indent=2))
    print("-" * 60)
    print("ERROR METADATA:")
    print(json.dumps(exc.errors(), indent=2))
    print("!" * 60 + "\n")

    return JSONResponse(status_code=422, content={"detail": exc.errors()})

# --- 3. Endpoints ---
@app.post("/v1/embeddings")
@app.post("/embeddings")
async def get_embeddings(data: OpenAIEmbeddingRequest):
    # Flatten single string input to array
    texts = [data.input] if isinstance(data.input, str) else data.input
    if not texts:
        return {"object": "list", "data": [], "model": data.model}
    
    raw_embeddings = bi_encoder.encode(texts).tolist()
    formatted_data = [EmbeddingObject(embedding=vec, index=idx)
        for idx, vec in enumerate(raw_embeddings)]
    return OpenAIEmbeddingResponse(data=formatted_data, model=data.model)

@app.post("/v1/rerank")
@app.post("/rerank")
async def score_pairs(data: OpenAIRerankRequest):
    docs = [data.documents] if isinstance(data.documents, str) else data.documents
    if not docs:
        return {"object": "list", "data": [], "model": data.model}
        
    pairs = [[data.query, doc] for doc in docs]
    raw_scores = cross_encoder.predict(pairs)
    
    if getattr(raw_scores, "ndim", 1) == 2:
        # 1. Convert raw logits to probabilities via softmax
        exp_scores = np.exp(raw_scores - np.max(raw_scores, axis=1, keepdims=True))
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        # 2. Extract entailment and contradiction probabilities
        entail_probs = probs[:, ENTAIL_IDX]
        contra_probs = probs[:, CONTRA_IDX]
        
        # 3. Apply multiplicative contradiction penalty (stays strictly in [0.0, 1.0])
        penalized_scores = entail_probs * (1.0 - contra_probs)
        scores = penalized_scores.tolist()
    else:
        scores = raw_scores.tolist()
    
    results = [
        RerankResult(index=idx, relevance_score=float(score), document=doc)
        for idx, (doc, score) in enumerate(zip(docs, scores))
    ]
    return OpenAIRerankResponse(data=results, model=data.model)