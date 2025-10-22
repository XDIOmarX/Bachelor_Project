import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Check if CUDA is available
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    "gpt2", 
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Refined prompt for focused generation
prompt = "def hello_world():\n    # A simple Python function that prints a greeting\n    print('Hello, World!')\n"

# Prepare input
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Move model to the appropriate device
model = model.to(device)

# Generate text with controlled sampling
generated_ids = model.generate(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_new_tokens=50,  # Limit output length
    do_sample=True,
    temperature=0.7,     # Adjust temperature for balanced creativity
    top_k=50,            # Restrict token sampling
    pad_token_id=tokenizer.eos_token_id,
    stop_token="\n\n"    # Stop generation after a coherent block
)

# Decode and print the output
output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

# Clean up any repetition or artifacts
cleaned_output = output.split("\n\n")[0]  # Only keep the first coherent block
print(cleaned_output)
