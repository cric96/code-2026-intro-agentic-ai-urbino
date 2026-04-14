
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI


def food_classifier_zero_shot(input: str, llm: ChatOpenAI) -> str:
    """
    A simple zero-shot classifier. 
    Zero-shot means we give the model a task without any examples of how to perform it.
    It relies entirely on the model's pre-trained knowledge and instructions.
    
    Note: Small models often struggle with zero-shot instructions or output formatting.
    """
    
    prompt = f"""
    Classify the following sentence about food into one of the following categories:
    - "fast food"
    - "healthy food"
    
    Reply with only the category name (fast food or healthy food), without any explanation.
    
    Sentence: "{input}"
    
    Category:
    """
    
    response = llm.invoke(prompt)
    return response.content.strip()


llm = ChatOpenAI(
    model="smollm2", 
    base_url="http://localhost:11434/v1", 
    api_key="ollama"
)
sentence = "I love eating burgers and fries!"
print(f"Input sentence: {sentence}")
result = food_classifier_zero_shot(sentence, llm)
print(f"Classification result: {result}")
print("Expected: fast food")
another_sentence = "I enjoy a fresh salad with lots of veggies."
print(f"Input sentence: {another_sentence}")
result2 = food_classifier_zero_shot(another_sentence, llm)
print(f"Classification result: {result2}")
print("Expected: healthy food")

print("Is the output consistent?")
interactions = 10
for i in range(interactions):
    result = food_classifier_zero_shot(sentence, llm)
    print(f"Interaction {i+1}: {result}")
    

def food_classifier_few_shot(input: str, llm: ChatOpenAI) -> str:
    """
    A simple few-shot classifier. 
    Unlike zero-shot, we provide explicit examples of inputs and desired outputs.
    This helps the model understand the exact format and nuance required,
    especially for smaller models that might struggle with abstract instructions.
    """
    
    examples = [
        {"input": "I love eating burgers and fries!", "output": "fast food"},
        {"input": "I enjoy a fresh salad with lots of veggies.", "output": "healthy food"}
    ]
    
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Sentence: \"{input}\""),
        ("ai", "{output}")
    ])
    
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )
    
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify the following sentence about food into one of the following categories:\n- fast food\n- healthy food\n\nReply with only the category name (fast food or healthy food), without any explanation."),
        few_shot_prompt,
        ("human", "Now classify this new sentence:\n\nSentence: \"{input}\"")
    ])
    
    chain = final_prompt | llm
    response = chain.invoke({"input": input})
    return response.content.strip()


for i in range(interactions):
    result = food_classifier_few_shot(sentence, llm)
    print(f"Few-shot Interaction {i+1}: {result}")