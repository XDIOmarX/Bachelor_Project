from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
import torch
from seqeval.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# Load the fine-tuned model and tokenizer
model_path = "./fine_tuned_model"  # Path where the model was saved
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# Define the label-to-ID and ID-to-label mappings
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

# Load and preprocess the test dataset
test_sentences = []
test_labels = []
sentence = []
labels = []

with open('cleananercorp_TEST.txt', 'r', encoding='utf-8') as file:
    for line in file:
        line = line.strip()
        if line:  # If line is not empty, add token and label
            token, label = line.split()
            sentence.append(token)
            labels.append(label_to_id[label])  # Convert tag to its integer ID
        else:  # Empty line indicates the end of a sentence
            test_sentences.append(sentence)
            test_labels.append(labels)
            sentence = []
            labels = []

# Tokenize and align labels for the test dataset
def tokenize_and_align_labels(tokens, labels):
    tokenized_inputs = tokenizer(tokens, is_split_into_words=True, truncation=True, padding="max_length", max_length=128)
    word_ids = tokenized_inputs.word_ids()

    label_ids = []
    previous_word_idx = None
    for word_idx in word_ids:
        if word_idx is None:
            label_ids.append(-100)
        elif word_idx != previous_word_idx:  # Only label the first token of each word
            label_ids.append(labels[word_idx])
        else:
            label_ids.append(-100)
        previous_word_idx = word_idx

    tokenized_inputs["labels"] = label_ids
    return tokenized_inputs

# Prepare test dataset for predictions
tokenized_test_dataset = [tokenize_and_align_labels(tokens, labels) for tokens, labels in zip(test_sentences, test_labels)]

# Perform predictions
model.eval()
predictions, true_labels = [], []

for item in tokenized_test_dataset:
    inputs = {key: torch.tensor([val]) for key, val in item.items() if key != "labels"}
    labels = item["labels"]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_ids = torch.argmax(logits, dim=2).squeeze().tolist()

    # Remove padding and convert IDs back to labels
    predicted_labels = [id_to_label[pred] for pred, lbl in zip(predicted_ids, labels) if lbl != -100]
    true_labels_seq = [id_to_label[lbl] for lbl in labels if lbl != -100]

    predictions.append(predicted_labels)
    true_labels.append(true_labels_seq)

# Calculate evaluation metrics
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions)
recall = recall_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions)

# Print evaluation results
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("\nClassification Report:\n", classification_report(true_labels, predictions))

################################################################################################################################
# after decreasing bias

from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
import torch
from seqeval.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# Load the fine-tuned model and tokenizer
model_path = "./fine_tuned_model_new2"  # Path where the model was saved
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# Define the label-to-ID and ID-to-label mappings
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

# Load and preprocess the test dataset
test_sentences = []
test_labels = []
sentence = []
labels = []

with open('cleananercorp_TEST.txt', 'r', encoding='utf-8') as file:
    for line in file:
        line = line.strip()
        if line:  # If line is not empty, add token and label
            token, label = line.split()
            sentence.append(token)
            labels.append(label_to_id[label])  # Convert tag to its integer ID
        else:  # Empty line indicates the end of a sentence
            test_sentences.append(sentence)
            test_labels.append(labels)
            sentence = []
            labels = []

# Tokenize and align labels for the test dataset
def tokenize_and_align_labels(tokens, labels):
    tokenized_inputs = tokenizer(tokens, is_split_into_words=True, truncation=True, padding="max_length", max_length=128)
    word_ids = tokenized_inputs.word_ids()

    label_ids = []
    previous_word_idx = None
    for word_idx in word_ids:
        if word_idx is None:
            label_ids.append(-100)
        elif word_idx != previous_word_idx:  # Only label the first token of each word
            label_ids.append(labels[word_idx])
        else:
            label_ids.append(-100)
        previous_word_idx = word_idx

    tokenized_inputs["labels"] = label_ids
    return tokenized_inputs

# Prepare test dataset for predictions
tokenized_test_dataset = [tokenize_and_align_labels(tokens, labels) for tokens, labels in zip(test_sentences, test_labels)]

# Perform predictions
model.eval()
predictions, true_labels = [], []

for item in tokenized_test_dataset:
    inputs = {key: torch.tensor([val]) for key, val in item.items() if key != "labels"}
    labels = item["labels"]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_ids = torch.argmax(logits, dim=2).squeeze().tolist()

    # Remove padding and convert IDs back to labels
    predicted_labels = [id_to_label[pred] for pred, lbl in zip(predicted_ids, labels) if lbl != -100]
    true_labels_seq = [id_to_label[lbl] for lbl in labels if lbl != -100]

    predictions.append(predicted_labels)
    true_labels.append(true_labels_seq)

# Calculate evaluation metrics
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions)
recall = recall_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions)

# Print evaluation results
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("\nClassification Report:\n", classification_report(true_labels, predictions))

################################################################################################################################

from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, DataCollatorForTokenClassification
from datasets import load_dataset
import numpy as np
from evaluate import load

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

# Initialize Trainer
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=data_collator,  # Add dynamic padding 
)

# Evaluate the fine-tuned model
results = trainer.evaluate(eval_dataset=tokenized_test_dataset["train"])

# Print evaluation results
print(results)
