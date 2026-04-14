from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import datetime

@tool
def get_current_time() -> str:
    """Returns the current time in HH:MM format."""
    return datetime.datetime.now().strftime("%H:%M")

@tool
def get_current_date() -> str:
    """Returns the current date in YYYY-MM-DD format."""
    return datetime.datetime.now().strftime("%Y-%m-%d")

if __name__ == "__main__":
    # OLLAMA url (OpenAI compatible endpoint)
    base_url = "http://localhost:11434/v1"
    model_name = "gemma4:e2b"

    llm = ChatOpenAI(
        model=model_name, 
        base_url=base_url,
        api_key="ollama",
        temperature=0
    )

    # Bind the tools to the LLM
    llm_with_tools = llm.bind_tools([get_current_time, get_current_date])

    # Invoke the model
    prompt = "What time is it and what is today's date?"
    print(f"Prompt: '{prompt}'\n")
    
    response = llm_with_tools.invoke(prompt)
    print("LLM decided to call the following tools:")
    for tool_call in response.tool_calls:
        print(f"- Tool Name: {tool_call['name']}")
        print(f"  Tool Args: {tool_call['args']}")
        

    # Finally, print the full response from the LLM
    print("Full response from LLM:")
    print(response.model_dump_json(indent=2))
    
    # without tool:
    print("\nWithout tool calls, the LLM response is:")
    response_no_tools = llm.invoke(prompt)
    print(response_no_tools.model_dump_json(indent=2))