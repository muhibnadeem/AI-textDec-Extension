from transformers import pipeline

# Load a more modern LLM content detector
detector = pipeline(
    "text-classification", 
    model="roberta-base-openai-detector"
    # model="SuperAnnotate/roberta-large-llm-content-detector"
)

text = "Artificial intelligence is transforming the future of software development."

# The output format remains the same, making it a drop-in replacement
result = detector(text)

print(result)