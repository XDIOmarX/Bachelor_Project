# import pandas as pd
# from transformers import AutoTokenizer, AutoModelForTokenClassification
# from datasets import Dataset

# # Load your Arabic BERT model
# model_checkpoint = "asafaya/bert-base-arabic"
# tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

# # Load your dataset
# data = pd.read_csv('balanced_anercorp_TRAIN.txt', sep=' ', names=['Word', 'Tag'], skip_blank_lines=True)

# # Define function to group words and tags by sentences
# def prepare_data(data):
#     words = []
#     tags = []
#     current_words = []
#     current_tags = []

#     for _, row in data.iterrows():
#         word, tag = row['Word'], row['Tag']
#         if pd.isna(word) or word == '':
#             # End of a sentence
#             if current_words:
#                 words.append(current_words)
#                 tags.append(current_tags)
#                 current_words = []
#                 current_tags = []
#         else:
#             current_words.append(word)
#             current_tags.append(tag)

#     # Ensure last sentence is included if no blank line at the end
#     if current_words:
#         words.append(current_words)
#         tags.append(current_tags)

#     return words, tags

# # Group the words and tags
# words, tags = prepare_data(data)
# data_dict = {'tokens': words, 'ner_tags': tags}

# # Convert to Hugging Face Dataset
# dataset = Dataset.from_dict(data_dict)

# # Tokenize and align labels for Arabic NER
# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
#     labels = []

#     for i, label in enumerate(examples["ner_tags"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         previous_word_idx = None
#         label_ids = []

#         for word_idx in word_ids:
#             if word_idx is None:
#                 label_ids.append(-100)
#             elif word_idx != previous_word_idx:
#                 label_ids.append(label[word_idx])
#             else:
#                 label_ids.append(-100)  # Only label the first sub-token
        
#             previous_word_idx = word_idx

#         labels.append(label_ids)

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Apply tokenization
# tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# import pandas as pd
# from transformers import AutoTokenizer
# from datasets import Dataset
# import random

# # Load the tokenizer
# tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

# # Sample mapping of labels to integer IDs
# label_to_id = {
#     'O': 0,
#     'B-ORG': 1,
#     'I-ORG': 2,
#     'B-LOC': 3,
#     'I-LOC': 4,
#     'B-PERS': 5,
#     'I-PERS': 6,
#     'B-MISC': 7,
#     'I-MISC': 8
# }

# # Define reverse mapping if needed (for decoding later)
# id_to_label = {v: k for k, v in label_to_id.items()}

# # Function to prepare dataset with labels as integers
# def prepare_data(file_path):
#     data = pd.read_csv(file_path, sep=" ", names=["Word", "Tag"])
    
#     # Replace tag strings with their integer mappings
#     data["Tag"] = data["Tag"].map(label_to_id)
    
#     # Separate sentences based on empty lines or custom logic
#     words, tags, temp_words, temp_tags = [], [], [], []
#     for _, row in data.iterrows():
#         if row["Word"] == "":
#             words.append(temp_words)
#             tags.append(temp_tags)
#             temp_words, temp_tags = [], []
#         else:
#             temp_words.append(row["Word"])
#             temp_tags.append(row["Tag"])
    
#     # Append any remaining words and tags as a sentence
#     if temp_words:
#         words.append(temp_words)
#         tags.append(temp_tags)

#     return words, tags

# # Tokenize and align labels function
# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(
#         examples["tokens"],
#         padding=True,
#         truncation=True,
#         is_split_into_words=True
#     )
    
#     labels = []
#     for i, label in enumerate(examples["ner_tags"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         label_ids = []
#         for word_id in word_ids:
#             if word_id is None:
#                 label_ids.append(-100)
#             else:
#                 label_ids.append(label[word_id])
#         labels.append(label_ids)
    
#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Load the training data and prepare it
# file_path = "balanced_anercorp_TRAIN.txt"  # Path to your dataset file
# words, tags = prepare_data(file_path)

# # Create a dataset dictionary
# data_dict = {"tokens": words, "ner_tags": tags}

# # Convert to Hugging Face dataset format
# dataset = Dataset.from_dict(data_dict)

# # Tokenize and align the dataset
# tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# print("Tokenization and alignment complete. Dataset is ready for training.")

##########################################################################################################

import pandas as pd
from transformers import AutoTokenizer
from datasets import Dataset

# Load the tokenizer for the correct Arabic BERT model
tokenizer = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv2")

# Sample mapping of labels to integer IDs
label_to_id = {
    'O': 0,
    'B-ORG': 1,
    'I-ORG': 2,
    'B-LOC': 3,
    'I-LOC': 4,
    'B-PERS': 5,
    'I-PERS': 6,
    'B-MISC': 7,
    'I-MISC': 8
}

# Define reverse mapping if needed (for decoding later)
id_to_label = {v: k for k, v in label_to_id.items()}

def prepare_data(file_path):
    words, tags, temp_words, temp_tags = [], [], [], []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):  # Add line_number here
            line = line.strip()  # Remove leading/trailing spaces

            if not line:  # Empty line indicates end of sentence
                if temp_words:  # Only append if there's data
                    words.append(temp_words)
                    tags.append(temp_tags)
                    temp_words, temp_tags = [], []  # Reset for next sentence
            else:
                # Check if the line contains exactly two values (word and tag)
                parts = line.split()
                if len(parts) == 2:
                    word, tag = parts
                    temp_words.append(word)
                    temp_tags.append(tag)
                else:
                    print(f"Skipping invalid line at line {line_number}: {line}")  # Print line number

        # Append any remaining sentence after the last empty line
        if temp_words:
            words.append(temp_words)
            tags.append(temp_tags)

    # Print the counts of sentences
    print("Total Sentences:", len(words))
    print("Total Tags:", len(tags))

    return words, tags

# Tokenize and align labels function
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        padding=True,
        truncation=True,
        is_split_into_words=True
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            else:
                label_ids.append(label[word_id])
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs

# Load the training data and prepare it
file_path = "cleananercorp_TRAIN.txt"  # Path to your dataset file
words, tags = prepare_data(file_path)

# Replace tag strings with their integer mappings
tags = [[label_to_id[tag] for tag in sentence_tags] for sentence_tags in tags]

# Create a dataset dictionary
data_dict = {"tokens": words, "ner_tags": tags}

# Print the dataset dictionary for verification
print("Data Dictionary (Sample):")
for i in range(min(5, len(data_dict["tokens"]))):  # Print up to 5 samples
    print(f"Sample {i + 1}:")
    print("Tokens:", data_dict["tokens"][i])
    print("NER Tags:", data_dict["ner_tags"][i])
    print("-" * 40)

# Convert to Hugging Face dataset format
dataset = Dataset.from_dict(data_dict)

# Tokenize and align the dataset
tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# Print a sample of the tokenized dataset
for i in range(min(5, len(tokenized_dataset))):  # Print up to 5 samples
    print(f"Sample {i + 1}:")
    print("Tokens:", tokenized_dataset[i]['input_ids'])
    print("Labels:", tokenized_dataset[i]['labels'])
    print("Decoded Tokens:", tokenizer.convert_ids_to_tokens(tokenized_dataset[i]['input_ids']))
    print("-" * 40)

print("Tokenization and alignment complete. Dataset is ready for training.")

##############################################################################################################################

# with open("balanced_anercorp_TRAIN_with_empty_lines.txt", 'r', encoding='utf-8') as f:
#     raw_lines = f.readlines()
#     for line in raw_lines:
#         print(f"Line: '{line}'")  # This will show you the exact content of each line


