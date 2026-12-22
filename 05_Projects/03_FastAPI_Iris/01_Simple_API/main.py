"""A small API over a list of items.

Trần Quang Minh – Meloncheo
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


def get_item() -> list[str]:
    return ["apple", "banana", "cherry", "durian", "elderberry"]


app = FastAPI(title="Simple API - List", version="1.0.0")

ITEMS = get_item()


@app.get("/items", summary="Return a list from items")
def items_endpoint() -> list[str]:
    return ITEMS


@app.get("/items/{item_id}", summary="Return one item by its index")
def read_item(item_id: int):
    if not 0 <= item_id < len(ITEMS):
        raise HTTPException(status_code=404, detail="Item not found")
    return {"item_id": item_id, "item": ITEMS[item_id]}


@app.get("/search", summary="Search items by text")
def search(q: str, limit: int = 3):
    hits = [i for i in ITEMS if q in i]
    return hits[:limit]


class NewItem(BaseModel):
    name: str


@app.post("/items", status_code=201, summary="Add an item")
def add_item(item: NewItem):
    ITEMS.append(item.name)
    return {"added": item.name, "count": len(ITEMS)}


@app.get("/health", summary="Liveness check")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
