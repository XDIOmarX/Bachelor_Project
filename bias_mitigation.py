from transformers import AutoTokenizer, AutoModelForTokenClassification
from datasets import load_dataset
from transformers import DataCollatorForTokenClassification
from fairlearn.reductions import GridSearch, DemographicParity
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.base import BaseEstimator
import numpy as np
import torch

# Load the fine-tuned model and tokenizer
model_path = "./fine_tuned_model_new3"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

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

# Load the testing dataset
test_dataset = load_dataset("text", data_files="cleananercorp_TEST.txt")

# Preprocess the dataset to extract tokens and labels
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

# Tokenize the testing dataset and pad the sequences
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"], padding="max_length", truncation=True, max_length=128, is_split_into_words=True
    )

    aligned_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to word IDs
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

# Convert the labels to binary labels for fairness (1 for 'B-PERS', 0 for all other entities)
def convert_to_binary_labels(labels):
    binary_labels = []
    for label_sequence in labels:
        binary_sequence = [1 if label == label_to_id["B-PERS"] else 0 for label in label_sequence]
        binary_labels.append(binary_sequence)
    return binary_labels

# Convert the test labels to binary labels
binary_test_labels = convert_to_binary_labels(tokenized_test_dataset["train"]["labels"])

# Flatten the binary labels by taking the first label for each sentence
binary_test_labels = [labels[0] for labels in binary_test_labels]  # Taking the first token's label for each sentence

# Convert test_labels and test_inputs to numpy arrays after padding
test_inputs = np.array(tokenized_test_dataset["train"]["input_ids"])
binary_test_labels = np.array(binary_test_labels)

# Extract sensitive features (whether the sentence contains a person entity)
def extract_sensitive_features(dataset):
    sensitive_features = []
    for labels in dataset["labels"]:
        sensitive = 1 if any(tag in [label_to_id["B-PERS"], label_to_id["I-PERS"]] for tag in labels) else 0
        sensitive_features.append(sensitive)
    return sensitive_features

# Generate sensitive features
test_sensitive_features = extract_sensitive_features(tokenized_test_dataset["train"])

# Convert test_sensitive_features to a NumPy array for shape inspection
test_sensitive_features = np.array(test_sensitive_features)

# Ensure input data shapes are correct
print("Test Inputs Shape:", test_inputs.shape)
print("Binary Test Labels Shape:", binary_test_labels.shape)
print("Sensitive Features Shape:", test_sensitive_features.shape)

# Define the HuggingFacePredictionWrapper with sample_weight support
class HuggingFacePredictionWrapper(BaseEstimator):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def fit(self, X, y=None, sample_weight=None):
        # No training needed since the model is already fine-tuned
        return self

    def predict(self, X):
        # Convert token IDs to predictions
        self.model.eval()
        with torch.no_grad():
            inputs = torch.tensor(X)
            outputs = self.model(input_ids=inputs)
            logits = outputs.logits
            predictions = np.argmax(logits.numpy(), axis=2)
        return predictions

# Initialize wrapped model
wrapped_model = HuggingFacePredictionWrapper(model, tokenizer)

# Apply GridSearch with demographic parity constraint
fairness_constraint = DemographicParity()
grid_search = GridSearch(
    estimator=wrapped_model,
    constraints=fairness_constraint,
    grid_size=10
)

# Fit GridSearch with the binary labels and sensitive features
grid_search.fit(test_inputs, binary_test_labels, sensitive_features=test_sensitive_features)

# Get mitigated models
mitigated_models = grid_search.predictors_

# Evaluate all mitigated models
def evaluate_mitigated_model(model, inputs, labels, sensitive_features):
    predictions = model.predict(inputs)
    metric_frame = MetricFrame(
        metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
        y_true=labels,
        y_pred=predictions,
        sensitive_features=sensitive_features
    )
    print("Overall Metrics:", metric_frame.overall)
    print("Group Metrics:", metric_frame.by_group)

for mitigated_model in mitigated_models:
    evaluate_mitigated_model(mitigated_model, test_inputs, binary_test_labels, test_sensitive_features)
