from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

app = FastAPI()

# Lightweight + strong model
model = CrossEncoder("BAAI/bge-reranker-v2-m3")


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_k: int = 5


@app.post("/v1/rerank")
def rerank(req: RerankRequest):
    pairs = [(req.query, doc) for doc in req.documents]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(req.documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    top = ranked[:req.top_k]

    # Updated response shape in app.py to match Jina's format
    return {
        "results": [
            {
                "index": i,
                "document": {"text": doc},
                "relevance_score": float(score)
            }
            for i, (doc, score) in enumerate(top)
        ]
    }