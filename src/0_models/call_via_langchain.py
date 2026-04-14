from langchain_openai import ChatOpenAI

# OLLAMA url (OpenAI compatible endpoint)
base_url = "http://localhost:11434/v1"
# Model name
model_name = "gemma4:e2b"

# Initialize the client via LangChain's OpenAI wrapper
llm = ChatOpenAI(
    model=model_name, 
    base_url=base_url,
    api_key="ollama" # Required but ignored
)

# Create a chat completion request
response = llm.invoke("Explain what an LLM is?")

print("Response from Ollama (via LangChain):")
print("-------------------")
print(response.content)

