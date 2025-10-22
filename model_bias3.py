from transformers import BertForTokenClassification, BertTokenizerFast
import torch
import numpy as np
from seqeval.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Load your fine-tuned model and tokenizer
model_name = "./wojoud_adversarial_model1"  # Path to your fine-tuned model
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

# Load the test data (test data should be in the format where each token is on a new line)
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

# Load your test file
test_file = "cleananercorp_TEST.txt"
sentences, true_labels_per_sentence = load_test_data(test_file)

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

# Flatten true labels and predicted labels for Seqeval
true_labels_flat = [item for sublist in true_labels_per_sentence for item in sublist]
predicted_labels_flat = predicted_labels

# Ensure lengths match
assert len(true_labels_flat) == len(predicted_labels_flat), f"Length mismatch: {len(true_labels_flat)} != {len(predicted_labels_flat)}"

# Now, use Seqeval to evaluate at the entity level
print("Entity-Level Evaluation using Seqeval:")
report = classification_report([true_labels_flat], [predicted_labels_flat])

# Display the classification report
print(report)

# Parse the classification report to extract precision, recall, and F1 score for each entity type
# The classification_report includes precision, recall, f1-score, support for each class
from sklearn.metrics import precision_recall_fscore_support

# Extract precision, recall, and F1 scores for each entity type directly from the classification report
# You can convert the classification report to a dictionary and extract the values
report_dict = classification_report([true_labels_flat], [predicted_labels_flat], output_dict=True)

# Extract values from the dictionary for precision, recall, and F1 score
entity_types = ['LOC', 'MISC', 'ORG', 'PERS']
precision = [report_dict[entity]['precision'] for entity in entity_types]
recall = [report_dict[entity]['recall'] for entity in entity_types]
f1_score = [report_dict[entity]['f1-score'] for entity in entity_types]

# Visualize precision, recall, and F1 score for each entity type using a bar chart
x = np.arange(len(entity_types))  # the label locations
width = 0.2  # the width of the bars

fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x - width, precision, width, label='Precision')
rects2 = ax.bar(x, recall, width, label='Recall')
rects3 = ax.bar(x + width, f1_score, width, label='F1 Score')

ax.set_xlabel('Entity Types')
ax.set_title('Precision, Recall, and F1 Score for Each Entity Type')
ax.set_xticks(x)
ax.set_xticklabels(entity_types)
ax.legend()

plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(true_labels_flat, predicted_labels_flat, labels=[ 'B-PERS', 'I-PERS', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG', 'B-MISC', 'I-MISC'])

# Create a heatmap for better visualization of confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['B-PERS', 'I-PERS', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG', 'B-MISC', 'I-MISC'], yticklabels=['O', 'B-PERS', 'I-PERS', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG', 'B-MISC', 'I-MISC'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()
