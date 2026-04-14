from langchain_openai import ChatOpenAI
from langchain.messages import AIMessage, SystemMessage, HumanMessage


class ShortTermMemory:
    """
    Manages a sliding window of conversation history.
    This ensures the context sent to the LLM doesn't grow indefinitely,
    which would eventually exceed the model's token limit.
    """
    def __init__(self, system_prompt: str, max_turns: int = 20):
        # We always keep the system prompt at the beginning to maintain agent behavior.
        self._history: list = [SystemMessage(content=system_prompt)]
        self._max_turns = max_turns

    def add_user(self, content: str) -> None:
        self._history.append(HumanMessage(content=content))
        self._trim()

    def add_assistant(self, content: str) -> None:
        self._history.append(AIMessage(content=content))

    def _trim(self) -> None:
        """
        Trims the history to keep only the system message and the last N turns.
        One 'turn' typically includes one human message and one AI message.
        """
        # Keep system message (index 0) + last max_turns * 2 messages
        if len(self._history) > 1 + self._max_turns * 2:
            self._history = [self._history[0]] + self._history[-(self._max_turns * 2):]

    @property
    def messages(self) -> list:
        return self._history
    
class SimpleMemoryBasedAgent:
    def __init__(self, system_prompt: str, llm):
        self.memory = ShortTermMemory(system_prompt)
        self.llm = llm

    def interact(self, user_input: str) -> str:
        self.memory.add_user(user_input)
        response = self.llm.invoke(self.memory.messages)
        self.memory.add_assistant(response.content)
        return response.content
    
class NoMemoryAgent:
    def __init__(self, system_prompt: str, llm):
        self.system_prompt = system_prompt
        self.llm = llm

    def interact(self, user_input: str) -> str:
        messages = [SystemMessage(content=self.system_prompt), HumanMessage(content=user_input)]
        response = self.llm.invoke(messages)
        return response.content
    
llm = ChatOpenAI(
    model="gemma4:e2b",
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)
system_prompt = "You are an assistant that helps users with their questions. Be concise and helpful."
agent = SimpleMemoryBasedAgent(system_prompt, llm)

print("Welcome to the Memory-Based Agent! Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Goodbye!")
        break
    response = agent.interact(user_input)
    print(f"Agent: {response}")