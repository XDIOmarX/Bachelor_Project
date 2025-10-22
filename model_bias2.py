#from transformers import BertForTokenClassification, BertTokenizer
# Use BertTokenizerFast instead of BertTokenizer
from transformers import BertForTokenClassification, BertTokenizerFast, BertTokenizer
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from fairlearn.metrics import MetricFrame
import matplotlib.pyplot as plt

# Load the fine-tuned model and fast tokenizer
model_name = "./fine_tuned_model_new2"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertForTokenClassification.from_pretrained(model_name)

#label map
label_map = {
    0: "O",
    1: "B-PERS",
    2: "I-PERS",
    3: "B-LOC",
    4: "I-LOC",
    5: "B-ORG",
    6: "I-ORG",
    7: "B-MISC",
    8: "I-MISC"
}

# Load your .txt testing dataset
def load_test_data(file_path):
    sentences, sentence_labels = [], []
    sentence, labels = [], []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line == "":
                if sentence:
                    sentences.append(sentence)
                    sentence_labels.append(labels)
                    sentence, labels = [], []
            else:
                word, label = line.split()
                sentence.append(word)
                labels.append(label)
        if sentence:  # Append the last sentence if file doesn't end with a newline
            sentences.append(sentence)
            sentence_labels.append(labels)
    
    return sentences, sentence_labels

# Load the test data
test_file = "cleananercorp_TEST.txt"
sentences, true_labels_per_sentence = load_test_data(test_file)

# Load the label-to-index mapping from the model config
#label_map = model.config.id2label  # Maps numeric class IDs to their respective string labels

# Define a function to make predictions and convert them to the correct string labels
def get_predictions(sentences):
    all_predictions = []
    for sentence in sentences:
        inputs = tokenizer(sentence, padding=True, truncation=True, return_tensors="pt", is_split_into_words=True)

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)

        # Convert predictions to string labels using the corrected label_map
        pred_ids = predictions[0].tolist()
        word_ids = inputs.word_ids()

        sentence_predictions = []
        previous_word_id = None
        for i, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            if word_id != previous_word_id:  # Only add prediction for the first subword
                sentence_predictions.append(label_map[pred_ids[i]])  # Map to string label
            previous_word_id = word_id

        all_predictions.extend(sentence_predictions)

    return all_predictions

# Generate string predictions
predicted_labels = get_predictions(sentences)
true_labels = [label for sentence in true_labels_per_sentence for label in sentence]  # Flatten true labels

# Check if lengths match
assert len(true_labels) == len(predicted_labels), f"Length mismatch: {len(true_labels)} != {len(predicted_labels)}"

# Now you can proceed with MetricFrame as both true_labels and predicted_labels are strings
sensitive_features = [label.split('-')[1] if '-' in label else label for label in true_labels]  # Simplified sensitive features

# Define the set of all possible labels
all_labels = list(set(true_labels))  # Extract unique labels from the dataset

# Define error and fairness metrics
def compute_error_metric(metric_value, sample_size):
    metric_value /= sample_size if sample_size > 0 else 0
    return 1.96 * np.sqrt(metric_value * (1.0 - metric_value)) / np.sqrt(sample_size)

# Define false positive rate and false negative rate metrics
def false_positive_rate(y_true, y_pred, label_idx=0):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=all_labels)
    fp = conf_matrix[:, label_idx].sum() - conf_matrix[label_idx, label_idx]
    tn_fp_sum = conf_matrix.sum() - conf_matrix[label_idx, :].sum()
    return fp / tn_fp_sum if tn_fp_sum > 0 else 0.0

def false_negative_rate(y_true, y_pred, label_idx=0):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=all_labels)
    fn = conf_matrix[label_idx, :].sum() - conf_matrix[label_idx, label_idx]
    tp_fn_sum = conf_matrix[label_idx, :].sum()
    if tp_fn_sum == 0:  # Handle cases with no true positives or false negatives
        return 0.0
    return fn / tp_fn_sum

# Updated false negative error to match logic
def false_negative_error(y_true, y_pred, label_idx=0):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=all_labels)
    fn = conf_matrix[label_idx, :].sum() - conf_matrix[label_idx, label_idx]
    tp_fn_sum = conf_matrix[label_idx, :].sum()
    if tp_fn_sum == 0:  # Avoid division by zero
        return 0.0
    return compute_error_metric(fn, tp_fn_sum)

# Set default label_idx in the error functions
def false_positive_error(y_true, y_pred, label_idx=0):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=all_labels)
    fp = conf_matrix[:, label_idx].sum() - conf_matrix[label_idx, label_idx]
    tn_fp_sum = conf_matrix.sum() - conf_matrix[label_idx, :].sum()
    return compute_error_metric(fp, tn_fp_sum)

# Adjust balanced_accuracy_error to use default label_idx
def balanced_accuracy_error(y_true, y_pred):
    fpr_error = false_positive_error(y_true, y_pred)  # Uses default label_idx
    fnr_error = false_negative_error(y_true, y_pred)  # Uses default label_idx
    return np.sqrt(fnr_error**2 + fpr_error**2) / 2

# Update fairness metrics dictionary to include false positive/negative rates
fairness_metrics = {
    "accuracy": accuracy_score,
    "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average='macro', labels=all_labels, zero_division=0),
    "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average='macro', labels=all_labels),
    "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro', labels=all_labels),
    "false_positive_rate": lambda y_true, y_pred: false_positive_rate(y_true, y_pred, label_idx=all_labels.index("O")),
    "false_positive_error": lambda y_true, y_pred: false_positive_error(y_true, y_pred, label_idx=all_labels.index("O")),
    "false_negative_rate": lambda y_true, y_pred: false_negative_rate(y_true, y_pred, label_idx=all_labels.index("O")),
    "false_negative_error": lambda y_true, y_pred: false_negative_error(y_true, y_pred, label_idx=all_labels.index("O")),
    "balanced_acc_error": balanced_accuracy_error,
}

# MetricFrame for disaggregated metrics
metricframe_unmitigated = MetricFrame(
    metrics=fairness_metrics,
    y_true=true_labels,
    y_pred=predicted_labels,
    sensitive_features=sensitive_features
)

# Print the label map to confirm correct label-to-index mapping
print("Label map:", label_map)

# Inspect the first 20 labels in true_labels and predicted_labels
print("True labels sample:", true_labels[:20])
print("Predicted labels sample:", predicted_labels[:20])

# Display the disaggregated metrics
metrics_to_report = ["accuracy", "false_positive_rate", "false_negative_rate", "precision", "recall", "f1"]
print(metricframe_unmitigated.by_group[metrics_to_report])

# Function to plot metrics with error bars
def plot_group_metrics_with_error_bars(metricframe, metric, error_name):
    grouped_metrics = metricframe.by_group
    point_estimates = grouped_metrics[metric]
    error_bars = grouped_metrics[error_name]
    lower_bounds = point_estimates - error_bars
    upper_bounds = point_estimates + error_bars

    x_axis_names = [str(name) for name in error_bars.index.to_flat_index().tolist()]
    plt.vlines(x_axis_names, lower_bounds, upper_bounds, linestyles="dashed", alpha=0.95)
    plt.scatter(x_axis_names, point_estimates, s=25)
    plt.xticks(rotation=0)
    plt.ylabel(metric)
    plt.show()

# Plot the false positive rate with error bars
plot_group_metrics_with_error_bars(metricframe_unmitigated, "false_positive_rate", "false_positive_error")

# Plot the false negative rate with error bars
plot_group_metrics_with_error_bars(metricframe_unmitigated, "false_negative_rate", "false_negative_error")

# Plot all metrics in a bar chart with an adjusted layout
metricframe_unmitigated.by_group[metrics_to_report].plot.bar(
    subplots=True, layout=[2, 3], figsize=[15, 8], legend=None, rot=0
)
plt.show()

##########################################
from transformers import BertForTokenClassification, BertTokenizerFast
from seqeval.metrics import classification_report
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import numpy as np

# Load the fine-tuned model and tokenizer
model_name = "./wojoud3_fine_tuned_model"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertForTokenClassification.from_pretrained(model_name)

# Label map
label_map = {
    0: "O",
    1: "B-PERS",
    2: "I-PERS",
    3: "B-LOC",
    4: "I-LOC",
    5: "B-ORG",
    6: "I-ORG",
    7: "B-MISC",
    8: "I-MISC"
}

# Load the test dataset
def load_test_data(file_path):
    sentences, sentence_labels = [], []
    sentence, labels = [], []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line == "":  # End of a sentence
                if sentence:
                    sentences.append(sentence)
                    sentence_labels.append(labels)
                    sentence, labels = [], []
            else:
                word, label = line.split()
                sentence.append(word)
                labels.append(label)
        if sentence:  # Append the last sentence if file doesn't end with a newline
            sentences.append(sentence)
            sentence_labels.append(labels)

    return sentences, sentence_labels

# Load the test data
test_file = "cleananercorp_TEST.txt"
sentences, true_labels_per_sentence = load_test_data(test_file)

# Define a function to get predictions
def get_predictions(sentences):
    predictions_per_sentence = []
    for sentence in sentences:
        inputs = tokenizer(sentence, padding=True, truncation=True, return_tensors="pt", is_split_into_words=True)

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)

        # Convert predictions to string labels
        pred_ids = predictions[0].tolist()
        word_ids = inputs.word_ids()

        sentence_predictions = []
        previous_word_id = None
        for i, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            if word_id != previous_word_id:  # Only add prediction for the first subword
                sentence_predictions.append(label_map[pred_ids[i]])
            previous_word_id = word_id

        predictions_per_sentence.append(sentence_predictions)

    return predictions_per_sentence

# Generate predictions
predicted_labels_per_sentence = get_predictions(sentences)

# Flatten true and predicted labels for token-level metrics
true_labels = [label for sentence in true_labels_per_sentence for label in sentence]
predicted_labels = [label for sentence in predicted_labels_per_sentence for label in sentence]

# Entity-level evaluation using seqeval
print("\nEntity-Level Evaluation (Seqeval Metrics):")
print(classification_report(true_labels_per_sentence, predicted_labels_per_sentence))

# Define sensitive features (e.g., entity type)
sensitive_features = [label.split('-')[1] if '-' in label else label for label in true_labels]

# Fairlearn metrics (use flattened labels)
fairness_metrics = {
    "accuracy": lambda y_true, y_pred: accuracy_score(y_true, y_pred),
    "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average="macro", zero_division=0),
    "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average="macro", zero_division=0),
    "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="macro", zero_division=0),
}

# Create MetricFrame for token-level evaluation
metricframe_unmitigated = MetricFrame(
    metrics=fairness_metrics,
    y_true=true_labels,
    y_pred=predicted_labels,
    sensitive_features=sensitive_features
)

# Display Fairlearn metrics by group
print("\nFairlearn Metrics by Group:")
print(metricframe_unmitigated.by_group)

# Plot metrics for sensitive features
def plot_fairness_metrics(metricframe, metric):
    grouped_metrics = metricframe.by_group
    values = grouped_metrics[metric]
    plt.bar(values.index, values)
    plt.xlabel("Sensitive Features")
    plt.ylabel(metric.capitalize())
    plt.title(f"{metric.capitalize()} by Sensitive Features")
    plt.show()

# Example: Plot F1 by sensitive features
plot_fairness_metrics(metricframe_unmitigated, "f1")
