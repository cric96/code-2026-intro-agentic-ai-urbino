from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import matplotlib.pyplot as plt
import os

@tool
def plot_bar_chart(categories: list[str], values: list[float], title: str, filename: str = "chart.png") -> str:
    """
    Generates a bar chart from the provided categories and values, saves it to a file, 
    and returns the absolute file path.
    """
    plt.figure(figsize=(8, 5))
    plt.bar(categories, values, color='skyblue')
    plt.xlabel('Categories')
    plt.ylabel('Values')
    plt.title(title)
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(filename)
    plt.close()
    
    return f"Chart successfully saved as {os.path.abspath(filename)}"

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

    # Bind the tool to the LLM
    llm_with_tools = llm.bind_tools([plot_bar_chart])

    prompt = "Please plot a bar chart of the sales for Q1 to Q4 with values 10, 15, 7, 20. Save it as 'sales_2026.png'"
    print(f"Prompt: '{prompt}'\n")
    
    response = llm_with_tools.invoke(prompt)

    print("LLM decided to call the following tools:")
    for tool_call in response.tool_calls:
        print(f"- Tool Name: {tool_call['name']}")
        print(f"  Tool Args: {tool_call['args']}")
        
        # Execute the tool to actually draw the plot
        if tool_call['name'] == 'plot_bar_chart':
            result = plot_bar_chart.invoke(tool_call['args'])
            print(f"  Execution Result: {result}\n")
