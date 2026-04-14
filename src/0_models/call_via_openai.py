from openai import OpenAI

# OLLAMA url
base_url = "http://localhost:11434/v1"
# Model name
model_name = "gemma4:e2b"

# Initialize the client
client = OpenAI(
    base_url=base_url,
    api_key="ollama",  # Required but ignored by local providers
)

# Create a chat completion request
response = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain what an LLM is."}
    ]
)

print("Response from Ollama:")
print("-------------------")
print("full response object:")
print(response.model_dump_json(indent=2))
print("\nExtracted content:")
print(response.choices[0].message.content)
    