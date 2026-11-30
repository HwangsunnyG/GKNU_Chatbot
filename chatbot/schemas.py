from typing import Literal
from pydantic import BaseModel, Field

class MessageSchema(BaseModel):
    role: Literal['user','assistant']
    content: str = Field(min_length=1, max_length=2000)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[MessageSchema] = Field(default_factory=list)
