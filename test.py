from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, DataCollatorForTokenClassification
from datasets import load_dataset
from evaluate import load
import numpy as np

# Define label mappings
label_to_id = {
    "O": 0,
    "B-PERS": 1,
    "I-PERS": 2,
    "B-LOC": 3,
    "I-LOC": 4,
    "B-ORG": 5,
    "I-ORG": 6,
    "B-MISC": 7,
    "I-MISC": 8
}
id_to_label = {v: k for k, v in label_to_id.items()}

# Load tokenizer and fine-tuned model
model_name = "./fine_tuned_model_with_weights_and_fairness"  # Path to your fine-tuned model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

# Load the testing dataset
test_dataset = load_dataset("text", data_files="cleananercorp_TEST.txt")

# Preprocess the dataset
def preprocess_dataset(example):
    tokens, labels = [], []
    for line in example["text"].splitlines():
        if line.strip():  # Ignore empty lines
            parts = line.split()  # Split by space
            token, tag = parts[0], parts[1]
            tokens.append(token)
            labels.append(label_to_id[tag])  # Convert tag to integer ID
    return {"tokens": tokens, "labels": labels}

test_dataset = test_dataset.map(preprocess_dataset)

# Tokenize and align labels
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",  # Add padding to max_length
        max_length=128,
    )

    aligned_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_id = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:  # Special tokens
                label_ids.append(-100)
            elif word_id != previous_word_id:  # Start of a new word
                label_ids.append(labels[word_id])
            else:  # Subword token
                label_ids.append(-100)
            previous_word_id = word_id
        aligned_labels.append(label_ids)

    tokenized_inputs["labels"] = aligned_labels
    return tokenized_inputs

tokenized_test_dataset = test_dataset.map(tokenize_and_align_labels, batched=True)

# Dynamic padding for evaluation
data_collator = DataCollatorForTokenClassification(tokenizer, padding=True)

# Define evaluation metrics using `seqeval`
metric = load("seqeval")

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [id_to_label[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]
    true_labels = [
        [id_to_label[l] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]
    results = metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

# Initialize Trainer with metrics computation
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=data_collator,  # Add dynamic padding
    compute_metrics=compute_metrics,
)

# Evaluate the fine-tuned model
results = trainer.evaluate(eval_dataset=tokenized_test_dataset["train"])

# Print evaluation results
print("Evaluation Results:")
print(results)

# Inspect some predictions
for i in range(3):  # Display predictions for the first 3 samples
    sample = tokenized_test_dataset["train"][i]
    inputs = tokenizer.decode(sample["input_ids"], skip_special_tokens=True)

    # Get predictions for the sample
    predictions = trainer.predict(tokenized_test_dataset["train"].select([i]))

    # Align predictions with labels and tokens
    predicted_labels = np.argmax(predictions.predictions[0], axis=1)
    decoded_predictions = [
        id_to_label[label] for label, word_id in zip(predicted_labels, sample["input_ids"]) if word_id != tokenizer.pad_token_id
    ]

    # Decode input tokens
    decoded_inputs = tokenizer.convert_ids_to_tokens(sample["input_ids"], skip_special_tokens=True)

    print(f"Sample {i + 1}:")
    print("Input Tokens:", decoded_inputs)
    print("Predicted Labels:", decoded_predictions)
