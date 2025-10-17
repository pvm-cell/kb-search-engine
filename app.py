from fastapi import FastAPI
from pydantic import BaseModel
import rag

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/query")
def get_answer(q: Query):
    ans = rag.query_kb(q.question)
    return {"answer": ans}
