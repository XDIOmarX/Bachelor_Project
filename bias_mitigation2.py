import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.postprocessing import RejectOptionClassification
from aif360.metrics import ClassificationMetric
from datasets import load_dataset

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

# Load the fine-tuned model and tokenizer
model_name = "./fine_tuned_model_new3"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

# Load your test dataset and preprocess it
test_dataset = load_dataset("text", data_files="cleananercorp_TEST.txt")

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

# Evaluate model to get predictions
trainer = Trainer(model=model, tokenizer=tokenizer)
predictions = trainer.predict(test_dataset["train"])
predicted_labels = np.argmax(predictions.predictions, axis=2)

# Align predictions, true labels, and tokens
aligned_data = []
for i, sample in enumerate(test_dataset["train"]):
    tokens = sample["tokens"]
    true_labels = [id_to_label[label] for label in sample["labels"]]
    pred_labels = [id_to_label[pred] for pred in predicted_labels[i][:len(true_labels)]]

    # Include a protected attribute (e.g., token gender, region, etc.)
    # Here we assume gender is based on token context (adjust for your dataset)
    protected_attribute = ["male" if token in ["غيث", "عبدالله"] else "female" for token in tokens]

    aligned_data.extend(zip(tokens, true_labels, pred_labels, protected_attribute))

# Create a DataFrame
df = pd.DataFrame(aligned_data, columns=["token", "true_label", "predicted_label", "protected_attribute"])

# Convert DataFrame to AIF360 Dataset
binary_label_dataset = BinaryLabelDataset(
    df=df,
    label_names=["predicted_label"],
    protected_attribute_names=["protected_attribute"]
)

# Define privileged and unprivileged groups
privileged_groups = [{"protected_attribute": "male"}]
unprivileged_groups = [{"protected_attribute": "female"}]

# Apply Post-processing: Reject Option Classification
roc = RejectOptionClassification(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
roc = roc.fit(binary_label_dataset, binary_label_dataset)

# Adjust predictions
postprocessed_predictions = roc.predict(binary_label_dataset)

# Evaluate fairness
metric = ClassificationMetric(binary_label_dataset, postprocessed_predictions, 
                               unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)

print("Original Disparate Impact:", metric.disparate_impact())
print("Post-processed Disparate Impact:", metric.disparate_impact())

# Save the post-processed results
postprocessed_df = postprocessed_predictions.convert_to_dataframe()[0]
postprocessed_df.to_csv("postprocessed_predictions.csv", index=False)
