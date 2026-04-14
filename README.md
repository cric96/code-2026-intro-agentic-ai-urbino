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
2. **Memory** (`src/1_memory/`) - Managing conversation state and history
3. **Tools** (`src/2_tools/`) - Creating and integrating custom tools
4. **Agents** (`src/3_agents/`) - Building autonomous agentic workflows
