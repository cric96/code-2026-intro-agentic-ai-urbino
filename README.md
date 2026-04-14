# Introduction to Agentic AI - Urbino 2026

Course material for building Agentic AI applications incrementally. 
This project demonstrates core concepts using **LangChain**, and **Ollama** for local LLM inference.

## Project Structure

```
src/
├── 0_models/    # LLM model integrations and configurations
├── 1_memory/    # Conversation memory and state management
├── 2_tools/     # Custom tool implementations and integrations
└── 3_agents/    # Agent implementations and orchestration
```

Each module is designed to be used incrementally during lessons, 
starting from basic model interactions and progressing to full agentic workflows.


## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** - Fast Python package installer and resolver
- **[Ollama](https://ollama.com/)** - Local LLM runner (must be installed and running)

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd code-2026-urbino-intro-agentic-ai
   ```

2. **Install dependencies with uv**:
   ```bash
   uv sync
   ```

3. **Pull an Ollama model** (e.g., gemma4:e2b or qwen3.5:0.8b):
   ```bash
   ollama pull gemma4:e2b
   ```

4. **Start Ollama** (if not already running):
   ```bash
   ollama serve
   ```

## Usage

Activate the virtual environment created by uv:

```bash
source .venv/bin/activate
```

Then run your can run any for the examples in src/, for example:

```bash
python src/0_models/call_via_openai.py
```

Or, you can directly us uv to run the examples without activating the environment:

```bash
uv run python src/0_models/call_via_openai.py
```

## Lesson Progression

1. **Models** (`src/0_models/`) - Basic LLM interactions with Ollama
This section covers four key ways to interact with LLMs:
- **Direct OpenAI API**: Using the OpenAI Python SDK to call local Ollama models (`call_via_openai.py`).
- **LangChain Integration**: Leveraging LangChain abstractions for model communication (`call_via_langchain.py`).
- **Prompt Engineering**: Comparing Zero-Shot and Few-Shot techniques for classification tasks (`prompt_engineering.py`).
- **Structured Output**: Forcing the LLM to return data in a specific Pydantic schema (`structured_output.py`).

Each example can be run directly using `uv`:

```bash
uv run python src/0_models/call_via_openai.py
# or
uv run python src/0_models/call_via_langchain.py
# etc...
```

2. **Memory** (`src/1_memory/`) - Managing conversation state and history
Understanding how to maintain context in a stateless LLM environment. 
- **Short-Term Memory**: Implementation of a message sliding window to keep context within token limits (`memory_example.py`).
- **Stateful vs Stateless Agents**: Demonstrating why memory is essential for coherent multi-turn conversations.

3. **Tools** (`src/2_tools/`) - Creating and integrating custom tools
Extending LLM capabilities by allowing them to call local Python functions.
- **Date/Time Tool**: A simple example of function calling to retrieve real-time information (`datetime_tools.py`).
- **Plotting Tool**: An advanced tool that allows the LLM to generate visual charts (bar, pie, line) using `matplotlib` (`plot_tools.py`).

4. **Agents** (`src/3_agents/`) - Building autonomous agentic workflows
Combining models, memory, and tools into a fully autonomous system.
- **Shared Agent Logic**: Common utilities for chart generation and file management (`drawing_agent_shared.py`).
- **GUI Drawing Agent**: A full **Streamlit** application featuring a persistent, tool-enabled agent that creates and modifies visualizations based on natural language (`gui_drawing_agent.py`).
