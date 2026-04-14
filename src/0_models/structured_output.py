from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

# 1. Define the expected schema using Pydantic
class SentimentResult(BaseModel):
    sentiment: str = Field(description="POSITIVE, NEGATIVE, or NEUTRAL")
    confidence: float = Field(ge=0.0, le=1.0)

# OLLAMA url (OpenAI compatible endpoint)
base_url = "http://localhost:11434/v1"
# Model name
model_name = "gemma4:e2b"

# Initialize the client via LangChain's OpenAI wrapper
llm = ChatOpenAI(
    model=model_name, 
    base_url=base_url,
    api_key="ollama", # Required but ignored
    temperature=0 # you want deterministic output for structured data
)

# 2. Bind the schema to the model
structured_llm = llm.with_structured_output(SentimentResult)

# 3. The output is directly a parsed Pydantic object!
result = structured_llm.invoke("This tool is incredibly useful.")
print(f"Sentiment: {result.sentiment}")
print(f"Confidence: {result.confidence}")
