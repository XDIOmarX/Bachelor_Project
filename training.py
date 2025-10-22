# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import load_dataset

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Load the dataset
# dataset = load_dataset("text", data_files="cleananercorp_TRAIN.txt")

# # Preprocess to separate tokens and labels, converting labels to integer IDs
# def preprocess_dataset(example):
#     tokens, labels = [], []
#     for line in example["text"].splitlines():
#         if line.strip():  # Ignore empty lines
#             parts = line.split()  # Split by space
#             token, tag = parts[0], parts[1]
#             tokens.append(token)
#             labels.append(label_to_id[tag])  # Convert tag to its integer ID
#     return {"tokens": tokens, "labels": labels}

# # Apply preprocessing to the dataset
# dataset = dataset.map(preprocess_dataset)

# # Split the dataset into train and validation sets
# dataset = dataset["train"].train_test_split(test_size=0.1)

# # Tokenize and align labels for model input
# def tokenize_and_align_labels(example):
#     # Tokenize inputs with padding and truncation
#     tokenized_inputs = tokenizer(example["tokens"], padding="max_length", truncation=True, is_split_into_words=True, max_length=128)

#     labels = []
#     for i, label in enumerate(example["labels"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         label_ids = [-100 if word_id is None else label[word_id] for word_id in word_ids]
#         labels.append(label_ids)
    
#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Tokenize the dataset
# tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# # Define training arguments
# training_args = TrainingArguments(
#     output_dir="./results",  # Directory to save model checkpoints and logs
#     evaluation_strategy="epoch",
#     learning_rate=2e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=3,
#     weight_decay=0.01,
# )

# # Initialize Trainer
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_dataset["train"],
#     eval_dataset=tokenized_dataset["test"],  # Use "test" as validation
# )

# # Start training
# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./fine_tuned_model")  # Save model
# tokenizer.save_pretrained("./fine_tuned_model")  # Save tokenizer


###############################################################################################################################################################
#after decreasing bias in dataset

# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import load_dataset
# from transformers import DataCollatorForTokenClassification
# from evaluate import load
# import numpy as np

# # Define the number of unique labels and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Label mapping
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }
# id_to_label = {v: k for k, v in label_to_id.items()}

# # Configure the model for token classification
# model.config.label2id = label_to_id
# model.config.id2label = id_to_label

# # Load and preprocess the training dataset
# dataset = load_dataset("text", data_files="cleananercorp_TRAIN_no_duplicates.txt")

# def preprocess_dataset(example):
#     tokens, labels = [], []
#     for line in example["text"].splitlines():
#         if line.strip():  # Ignore empty lines
#             parts = line.split()  # Split by space
#             token, tag = parts[0], parts[1]
#             tokens.append(token)
#             labels.append(label_to_id[tag])  # Convert tag to integer ID
#     return {"tokens": tokens, "labels": labels}

# # Apply preprocessing
# dataset = dataset.map(preprocess_dataset)

# # Split the dataset into train and validation sets
# dataset = dataset["train"].train_test_split(test_size=0.1)

# # Tokenize and align labels
# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(
#         examples["tokens"], truncation=True, is_split_into_words=True, max_length=128
#     )

#     aligned_labels = []
#     for i, labels in enumerate(examples["labels"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to word IDs
#         previous_word_id = None
#         label_ids = []
#         for word_id in word_ids:
#             if word_id is None:  # Special tokens
#                 label_ids.append(-100)
#             elif word_id != previous_word_id:  # Start of a new word
#                 label_ids.append(labels[word_id])
#             else:  # Subword token
#                 label_ids.append(-100)
#             previous_word_id = word_id
#         aligned_labels.append(label_ids)

#     tokenized_inputs["labels"] = aligned_labels
#     return tokenized_inputs

# # Tokenize the dataset
# tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# # Define training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     learning_rate=5e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=5,
#     weight_decay=0.01,
#     warmup_steps=500,
#     logging_dir="./logs",
#     logging_steps=10,
#     save_steps=500,
# )

# # Evaluation metrics
# metric = load("seqeval")

# def compute_metrics(predictions_and_labels):
#     predictions, labels = predictions_and_labels
#     predictions = np.argmax(predictions, axis=2)

#     true_predictions = [
#         [id_to_label[p] for p, l in zip(pred, label) if l != -100]
#         for pred, label in zip(predictions, labels)
#     ]
#     true_labels = [
#         [id_to_label[l] for p, l in zip(pred, label) if l != -100]
#         for pred, label in zip(predictions, labels)
#     ]
#     results = metric.compute(predictions=true_predictions, references=true_labels)
#     return {
#         "precision": results["overall_precision"],
#         "recall": results["overall_recall"],
#         "f1": results["overall_f1"],
#         "accuracy": results["overall_accuracy"],
#     }

# # Data collator for token classification
# data_collator = DataCollatorForTokenClassification(tokenizer)

# # Initialize Trainer
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_dataset["train"],
#     eval_dataset=tokenized_dataset["test"],
#     data_collator=data_collator,
#     tokenizer=tokenizer,
#     compute_metrics=compute_metrics,
# )

# # Train the model
# trainer.train()

# # Save the model and tokenizer
# trainer.save_model("./fine_tuned_model_new3")
# tokenizer.save_pretrained("./fine_tuned_model_new3")

# # Load and preprocess the testing dataset
# test_dataset = load_dataset("text", data_files="cleananercorp_TEST.txt")

# test_dataset = test_dataset.map(preprocess_dataset)

# tokenized_test_dataset = test_dataset.map(tokenize_and_align_labels, batched=True)

# # Evaluate the fine-tuned model
# results = trainer.evaluate(eval_dataset=tokenized_test_dataset["train"])

# print(results)

#######################################################################################################################################
#after applying mitigation
# import tensorflow as tf
# tf.compat.v1.disable_eager_execution()

# from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
# from datasets import load_dataset
# from transformers import DataCollatorForTokenClassification
# from aif360.datasets import StandardDataset
# from aif360.algorithms.preprocessing import Reweighing
# from aif360.algorithms.inprocessing import AdversarialDebiasing
# from evaluate import load
# import torch
# import torch.nn as nn
# import numpy as np
# import pandas as pd
# from collections import Counter
# from itertools import chain

# # Set device to GPU if available, else use CPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")

# # Define the number of unique labels and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Label mapping
# label_to_id = {
#     "O": 0,          # 'O' is the unprivileged class
#     "B-PERS": 1,     # 'B-PERS' is the privileged class
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }
# id_to_label = {v: k for k, v in label_to_id.items()}

# # Configure the model for token classification
# model.config.label2id = label_to_id
# model.config.id2label = id_to_label

# # Load and preprocess the dataset
# dataset = load_dataset("text", data_files="cleananercorp_TRAIN_no_duplicates.txt")

# def preprocess_dataset(example):
#     tokens, labels, protected = [], [], []
#     for line in example["text"].splitlines():
#         if line.strip():  # Ignore empty lines
#             parts = line.split()  # Split by space
#             token, tag = parts[0], parts[1]
#             tokens.append(token)
#             label_id = label_to_id[tag]  # Convert tag to integer ID
#             labels.append(label_id)
#             # Set protected attribute: "O" -> 0 (unprivileged), other tags -> 1 (privileged)
#             protected.append(0 if tag == "O" else 1)
#     return {"tokens": tokens, "labels": labels, "protected_attribute": protected}

# # Apply preprocessing
# dataset = dataset.map(preprocess_dataset)

# # Split the dataset into train and validation sets
# dataset = dataset["train"].train_test_split(test_size=0.1)

# # Tokenize and align labels
# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(
#         examples["tokens"], truncation=True, is_split_into_words=True, max_length=128
#     )
    
#     # Add word_ids to tokenized inputs
#     word_ids = []
#     for i in range(len(examples["tokens"])):
#         word_ids.append(tokenized_inputs.word_ids(batch_index=i))  # Get word ids for each example

#     aligned_labels = []
#     aligned_protected = []
    
#     for i, labels in enumerate(examples["labels"]):
#         word_id = word_ids[i]  # Get word ids for this example
#         previous_word_id = None
#         label_ids = []
#         protected_ids = []
#         for id, word_id in enumerate(word_ids[i]):
#             if word_id is None:  # Special tokens
#                 label_ids.append(-100)
#                 protected_ids.append(-100)
#             elif word_id != previous_word_id:  # Start of a new word
#                 label_ids.append(labels[word_id])
#                 protected_ids.append(examples["protected_attribute"][i][word_id])
#             else:  # Subword token
#                 label_ids.append(-100)
#                 protected_ids.append(-100)
#             previous_word_id = word_id
#         aligned_labels.append(label_ids)
#         aligned_protected.append(protected_ids)
    
#     # Include word_ids in tokenized inputs
#     tokenized_inputs["word_ids"] = word_ids
#     tokenized_inputs["labels"] = aligned_labels
#     tokenized_inputs["protected_attribute"] = aligned_protected
#     return tokenized_inputs

# # Tokenize the dataset
# tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# # Flatten the dataset: Ensure that each token gets its label and corresponding protected attribute
# flat_labels = []
# flat_protected = []
# flat_tokens = []

# # Flatten labels and protected attributes for each token, ensuring they are aligned
# for example in tokenized_dataset["train"]:
#     word_ids = example["word_ids"]  # Get the word-to-token alignment
#     tokenized_inputs = tokenizer.convert_ids_to_tokens(example["input_ids"])  # Get tokenized tokens back
    
#     # Ensure that each token has a corresponding label and protected attribute
#     for idx, token in enumerate(tokenized_inputs):
#         # Exclude special tokens or padding tokens
#         if token not in tokenizer.all_special_tokens:
#             word_id = word_ids[idx]  # Get the word id for the token
#             if word_id is not None:  # Only valid word ids should be included
#                 flat_labels.append(example["labels"][word_id])  # Align label with word id
#                 flat_protected.append(example["protected_attribute"][word_id])  # Align protected attribute with word id
#                 flat_tokens.append(token)  # Add token to the list

# # Calculate class weights based on the frequency of each class in the labels
# label_counts = Counter(flat_labels)
# total_labels = sum(label_counts.values())

# # Initialize class_weights for all labels in label_to_id, even if not in label_counts
# class_weights = {label: total_labels / label_counts.get(label, 1) for label in label_to_id}

# # Ensure 'O' is included even if it has no occurrences in the dataset
# if "O" not in class_weights:
#     class_weights["O"] = total_labels

# # Convert class weights to a tensor using label names from label_to_id
# class_weights_tensor = torch.tensor([class_weights.get(label, 1.0) for label in label_to_id.keys()]).to(device)

# # Print class weights to debug
# print(f"Class weights: {class_weights}")

# # Convert flat_labels and flat_protected to numeric if necessary
# # Ensure that labels are integers and protected attribute is numeric (0 or 1)
# flat_labels = [int(label) if isinstance(label, str) and label.isdigit() else label for label in flat_labels]
# flat_protected = [int(protected) if isinstance(protected, str) and protected.isdigit() else protected for protected in flat_protected]

# # Check if all lists have the same length
# print(f"Tokens: {len(flat_tokens)} | Labels: {len(flat_labels)} | Protected Attributes: {len(flat_protected)}")

# # Now check for mismatches in lengths
# assert len(flat_labels) == len(flat_protected) == len(flat_tokens), "Mismatch in length of lists!"

# df = pd.DataFrame({
#     "labels": flat_labels,
#     "protected_attribute": flat_protected
# })

# # Ensure all columns are numeric
# df = df.apply(pd.to_numeric, errors="coerce")
# if df.isnull().values.any():
#     raise ValueError("DataFrame contains non-numeric values. Check preprocessing.")

# # Ensure that 'labels' and 'protected_attribute' columns are integers
# df["labels"] = df["labels"].astype(int)  # Labels should be integers
# df["protected_attribute"] = df["protected_attribute"].astype(int)  # Protected attribute should be integers

# # Now you can proceed with the rest of the code to create the AIF360 dataset and apply bias mitigation
# # Dynamically set the privileged classes: all entity tags except "O"
# privileged_classes = [label_to_id[label] for label in label_to_id if label != "O"]

# # Create an AIF360 dataset
# aif_dataset = StandardDataset(df, label_name='labels', 
#                                favorable_classes=privileged_classes,  # All named entity classes are favorable
#                                protected_attribute_names=['protected_attribute'], 
#                                privileged_classes=[[1]],  # Privileged class is all entities except "O"
#                                )

# # In-Processing: Apply Adversarial Debiasing
# tf.compat.v1.reset_default_graph()
# sess = tf.compat.v1.Session()
# # Define privileged and unprivileged groups based on the protected attribute
# privileged_groups = [{'protected_attribute': 1}]  # Protected = 1 (entities)
# unprivileged_groups = [{'protected_attribute': 0}]  # Unprotected = 0 ("O")

# # Apply Reweighing for bias mitigation
# reweighing = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
# reweighed_dataset = reweighing.fit_transform(aif_dataset)

# adversarial_model = AdversarialDebiasing(
#     privileged_groups=privileged_groups,
#     unprivileged_groups=unprivileged_groups,
#     scope_name='debiased_classifier',
#     sess=sess
# )

# adversarial_model.fit(reweighed_dataset)

# # Define the compute_metrics function for evaluation
# metric = load("seqeval")

# def compute_metrics(p):
#     predictions, labels = p
#     predictions = np.argmax(predictions, axis=2)

#     true_predictions = [
#         [id_to_label[p] for (p, l) in zip(pred, label) if l != -100]
#         for pred, label in zip(predictions, labels)
#     ]
#     true_labels = [
#         [id_to_label[l] for (p, l) in zip(pred, label) if l != -100]
#         for pred, label in zip(predictions, labels)
#     ]
    
#     results = metric.compute(predictions=true_predictions, references=true_labels)
#     return {
#         "precision": results["overall_precision"],
#         "recall": results["overall_recall"],
#         "f1": results["overall_f1"],
#         "accuracy": results["overall_accuracy"],
#     }

# # Define training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     learning_rate=5e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=5,
#     weight_decay=0.01,
#     warmup_steps=500,
#     logging_dir="./logs",
#     logging_steps=10,
#     save_steps=500,
# )

# # Data collator for token classification
# data_collator = DataCollatorForTokenClassification(tokenizer)

# # Define train_dataset and eval_dataset explicitly
# train_dataset = tokenized_dataset["train"]
# eval_dataset = tokenized_dataset["test"]

# class WeightedTrainer(Trainer):
#     def __init__(self, *args, class_weights=None, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.class_weights = class_weights

#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         """
#         Compute the loss using the model and inputs, applying class weights if provided.
#         """
#         labels = inputs.get("labels")
#         outputs = model(**inputs)
#         logits = outputs.get("logits")

#         # Apply class weights if available
#         if self.class_weights is not None and labels is not None:
#             loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
#             loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
#         else:
#             # Default loss computation
#             loss = outputs.loss

#         return (loss, outputs) if return_outputs else loss

# trainer = WeightedTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=eval_dataset, # remove eval_dataset;
#     tokenizer=tokenizer,
#     data_collator=data_collator,
#     class_weights=class_weights_tensor,  # Your computed class weights
#     compute_metrics=compute_metrics,  # Your metric function
# )

# trainer.train()

# # Save the model and tokenizer
# trainer.save_model("./fine_tuned_model_with_weights_and_fairness")
# tokenizer.save_pretrained("./fine_tuned_model_with_weights_and_fairness")

# # Load and preprocess the testing dataset
# test_dataset = load_dataset("text", data_files="cleananercorp_TEST.txt")
# test_dataset = test_dataset.map(preprocess_dataset)
# tokenized_test_dataset = test_dataset.map(tokenize_and_align_labels, batched=True)

# # Evaluate the fine-tuned model
# results = trainer.evaluate(eval_dataset=tokenized_test_dataset["train"]) # evaluate on test (eval_dataset = tokenized_dataset["test"])

# print("Evaluation Results:", results)

############################################################################################################################################
# wojoud dataset

# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import Dataset
# from sklearn.model_selection import train_test_split

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }


# # Function to read the dataset
# def read_dataset(file_path):
#     tokens, labels = [], []  # Lists to store sentences and their labels
#     sentence_tokens, sentence_labels = [], []  # Temporary lists for the current sentence

#     with open(file_path, "r", encoding="utf-8") as file:
#         for line_num, line in enumerate(file, 1):  # Track line numbers for debugging
#             line = line.strip()
#             if not line:  # End of a sentence
#                 if sentence_tokens:  # Save the current sentence if not empty
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sentence_tokens, sentence_labels = [], []  # Reset for next sentence
#             else:
#                 parts = line.split()
#                 if len(parts) != 2:  # Skip malformed lines
#                     print(f"Skipping malformed line at {line_num}: '{line}'")
#                     continue
#                 token, tag = parts
#                 sentence_tokens.append(token)
#                 try:
#                     sentence_labels.append(label_to_id[tag])  # Convert tag to its ID
#                 except KeyError:
#                     print(f"Skipping unknown tag '{tag}' at line {line_num}")

#         # Add the last sentence if it wasn't followed by an empty line
#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)

#     return {"tokens": tokens, "labels": labels}

# # Load the training dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split the dataset into 80% train and 20% dev
# train_tokens, dev_tokens, train_labels, dev_labels = train_test_split(
#     train_data["tokens"], train_data["labels"], test_size=0.2, random_state=42
# )

# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels})

# # Tokenize and align labels for the model input
# def tokenize_and_align_labels(example):
#     tokenized_inputs = tokenizer(
#         example["tokens"],
#         padding="max_length",
#         truncation=True,
#         is_split_into_words=True,
#         max_length=128
#     )

#     labels = []
#     for word_ids in tokenized_inputs.word_ids():
#         if word_ids is None:
#             labels.append(-100)  # Special tokens get label -100
#         else:
#             labels.append(example["labels"][word_ids])

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Tokenize the datasets
# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=False)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=False)

# # Correct the number of training samples
# num_training_samples = len(train_data["tokens"])
# print(f"Number of training samples: {num_training_samples}")
# print(f"Training set size: {len(train_tokens)} sentences")
# print(f"Development set size: {len(dev_tokens)} sentences")

# # Proceed with training as before
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     logging_strategy="steps",
#     logging_steps=100,  # Log every 100 steps
#     learning_rate=5e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=20,
#     weight_decay=0.01,
#     save_total_limit=2,
#     logging_dir="./logs",
# )

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./wojoud3_fine_tuned_model")
# tokenizer.save_pretrained("./wojoud3_fine_tuned_model")

#################################################################################
#wojoud mitigation
# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import Dataset
# from sklearn.model_selection import train_test_split
# import torch

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Class weights calculated earlier

# class_weights = {
#     "O": 0.1271266724483935,
#     "I-ORG": 2.6959528315620904,
#     "B-ORG": 3.61689453125,
#     "B-PERS": 6.052127022168963,
#     "I-PERS": 6.544795900335749,
#     "B-LOC": 9.647564469914041,
#     "I-LOC": 34.896670854271356,
#     "B-MISC": 46.14244186046512,
#     "I-MISC": 69.31441048034934
# }
# # weight=Expected_freq/Observed_freq

# # Function to read the dataset
# def read_dataset(file_path):
#     tokens, labels = [], []  # Lists to store sentences and their labels
#     sentence_tokens, sentence_labels = [], []  # Temporary lists for the current sentence

#     with open(file_path, "r", encoding="utf-8") as file:
#         for line_num, line in enumerate(file, 1):  # Track line numbers for debugging
#             line = line.strip()
#             if not line:  # End of a sentence
#                 if sentence_tokens:  # Save the current sentence if not empty
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sentence_tokens, sentence_labels = [], []  # Reset for next sentence
#             else:
#                 parts = line.split()
#                 if len(parts) != 2:  # Skip malformed lines
#                     print(f"Skipping malformed line at {line_num}: '{line}'")
#                     continue
#                 token, tag = parts
#                 sentence_tokens.append(token)
#                 try:
#                     sentence_labels.append(label_to_id[tag])  # Convert tag to its ID
#                 except KeyError:
#                     print(f"Skipping unknown tag '{tag}' at line {line_num}")

#         # Add the last sentence if it wasn't followed by an empty line
#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)

#     return {"tokens": tokens, "labels": labels}

# # Load the training dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split the dataset into 80% train and 20% dev
# train_tokens, dev_tokens, train_labels, dev_labels = train_test_split(
#     train_data["tokens"], train_data["labels"], test_size=0.2, random_state=42
# )

# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels})

# # Tokenize and align labels for the model input
# def tokenize_and_align_labels(example):
#     tokenized_inputs = tokenizer(
#         example["tokens"],
#         padding="max_length",
#         truncation=True,
#         is_split_into_words=True,
#         max_length=128
#     )

#     labels = []
#     for word_ids in tokenized_inputs.word_ids():
#         if word_ids is None:
#             labels.append(-100)  # Special tokens get label -100
#         else:
#             labels.append(example["labels"][word_ids])

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Tokenize the datasets
# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=False)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=False)

# # Correct the number of training samples
# num_training_samples = len(train_data["tokens"])
# print(f"Number of training samples: {num_training_samples}")
# print(f"Training set size: {len(train_tokens)} sentences")
# print(f"Development set size: {len(dev_tokens)} sentences")

# # Define the loss function with class weights
# class_weights_tensor = torch.tensor(list(class_weights.values())).to(model.device)

# # Define the training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     logging_strategy="steps",
#     logging_steps=100,  # Log every 100 steps
#     learning_rate=7e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=10,
#     weight_decay=0.01,
#     save_total_limit=2,
#     logging_dir="./logs",
# )

# # Custom Trainer class with weighted loss
# class WeightedTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         # Forward pass
#         outputs = model(**inputs)
#         logits = outputs.logits
#         labels = inputs["labels"]

#         # Calculate weighted loss
#         loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor, reduction="mean")
#         loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))

#         return (loss, outputs) if return_outputs else loss

# # Initialize the trainer with the custom trainer class
# trainer = WeightedTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# # Train the model
# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./wojoud2_mitigated_fine_tuned_model")
# tokenizer.save_pretrained("./wojoud2_mitigated_fine_tuned_model")
#############################################################################################

from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
from datasets import load_dataset

# Define the number of unique labels for NER and model name
num_labels = 9
model_name = "aubmindlab/bert-base-arabertv2"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# Create a mapping for the label tags to integer IDs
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

# Load the dataset
dataset = load_dataset("text", data_files="train_wojoud_new.txt")

# Preprocess to separate tokens and labels, converting labels to integer IDs
def preprocess_dataset(example):
    tokens, labels = [], []
    for line in example["text"].splitlines():
        if line.strip():  # Ignore empty lines
            parts = line.split()  # Split by space
            token, tag = parts[0], parts[1]
            tokens.append(token)
            labels.append(label_to_id[tag])  # Convert tag to its integer ID
    return {"tokens": tokens, "labels": labels}

# Apply preprocessing to the dataset
dataset = dataset.map(preprocess_dataset)

# Split the dataset into 80% training and 20% development (validation) sets
train_test_split = dataset["train"].train_test_split(test_size=0.2, seed=42)
train_dataset = train_test_split["train"]
dev_dataset = train_test_split["test"]

# Tokenize and align labels for model input
def tokenize_and_align_labels(example):
    # Tokenize inputs with padding and truncation
    tokenized_inputs = tokenizer(example["tokens"], padding="max_length", truncation=True, is_split_into_words=True, max_length=128)

    labels = []
    for i, label in enumerate(example["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = [-100 if word_id is None else label[word_id] for word_id in word_ids]
        labels.append(label_ids)
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

# Tokenize the train and development datasets
tokenized_train_dataset = train_dataset.map(tokenize_and_align_labels, batched=True)
tokenized_dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=True)

# Define training arguments
training_args = TrainingArguments(
    output_dir="./results",  # Directory to save model checkpoints and logs
    evaluation_strategy="epoch",  # Evaluate after each epoch
    logging_strategy="steps",
    logging_steps=100,  # Log every 100 steps
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_dev_dataset,  # Use the dev set as validation
)

# Start training
trainer.train()

# Save the fine-tuned model and tokenizer
trainer.save_model("./wojoud_fine_tuned_modelnew")  # Save model
tokenizer.save_pretrained("./wojoud_fine_tuned_modelnew")  # Save tokenizer

################################################################################################################

# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, EarlyStoppingCallback
# from datasets import load_dataset

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Load the dataset
# dataset = load_dataset("text", data_files="cleananercorp_TRAIN_no_duplicates.txt")

# # Preprocess to separate tokens and labels, converting labels to integer IDs
# def preprocess_dataset(example):
#     tokens, labels = [], []
#     for line in example["text"].splitlines():
#         if line.strip():  # Ignore empty lines
#             parts = line.split()  # Split by space
#             token, tag = parts[0], parts[1]
#             tokens.append(token)
#             labels.append(label_to_id[tag])  # Convert tag to its integer ID
#     return {"tokens": tokens, "labels": labels}

# # Apply preprocessing to the dataset
# dataset = dataset.map(preprocess_dataset)

# # Split the dataset into 80% training and 20% development (validation) sets
# train_test_split = dataset["train"].train_test_split(test_size=0.2, seed=42)
# train_dataset = train_test_split["train"]
# dev_dataset = train_test_split["test"]

# # Tokenize and align labels for model input
# def tokenize_and_align_labels(example):
#     # Tokenize inputs with padding and truncation
#     tokenized_inputs = tokenizer(example["tokens"], padding="max_length", truncation=True, is_split_into_words=True, max_length=128)

#     labels = []
#     for i, label in enumerate(example["labels"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         label_ids = [-100 if word_id is None else label[word_id] for word_id in word_ids]
#         labels.append(label_ids)
    
#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Tokenize the train and development datasets
# tokenized_train_dataset = train_dataset.map(tokenize_and_align_labels, batched=True)
# tokenized_dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=True)

# # Define training arguments with updated hyperparameters
# training_args = TrainingArguments(
#     output_dir="./results",  # Directory to save model checkpoints and logs
#     evaluation_strategy="steps",  # Evaluate every few steps
#     eval_steps=500,  # Evaluation frequency
#     logging_strategy="steps",
#     logging_steps=100,  # Log every 100 steps
#     learning_rate=3e-5,  # Reduced learning rate
#     per_device_train_batch_size=16,  # Batch size for training
#     per_device_eval_batch_size=16,  # Batch size for evaluation
#     num_train_epochs=10,  # Fewer epochs
#     weight_decay=0.01,
#     save_total_limit=2,  # Keep only 2 checkpoints
#     load_best_model_at_end=True,  # Load the best model at the end
# )

# # Initialize Trainer with Early Stopping
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=tokenized_train_dataset,
#     eval_dataset=tokenized_dev_dataset,  # Use the dev set as validation
#     callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],  # Stop early if no improvement for 3 evaluations
# )

# # Start training
# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./fine_tuned_model_updated")  # Save model
# tokenizer.save_pretrained("./fine_tuned_model_updated")  # Save tokenizer
################################################################################################################
# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import Dataset
# from sklearn.model_selection import train_test_split
# import torch
# from transformers import get_scheduler

# # Define the number of unique labels for NER and the model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# # Tokenizer converts text into token IDs that the model understands
# # Model is a pre-trained BERT model fine-tuned for token classification
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping from label tags to integer IDs
# label_to_id = {
#     "O": 0,  # Outside of a named entity
#     "B-PERS": 1,  # Beginning of a person's name
#     "I-PERS": 2,  # Continuation of a person's name
#     "B-LOC": 3,  # Beginning of a location's name
#     "I-LOC": 4,  # Continuation of a location's name
#     "B-ORG": 5,  # Beginning of an organization's name
#     "I-ORG": 6,  # Continuation of an organization's name
#     "B-MISC": 7,  # Beginning of a miscellaneous entity's name
#     "I-MISC": 8   # Continuation of a miscellaneous entity's name
# }

# # Class weights to address class imbalance, precomputed based on dataset
# class_weights = {
#     "O": 0.1271266724483935,
#     "I-ORG": 2.6959528315620904,
#     "B-ORG": 3.61689453125,
#     "B-PERS": 6.052127022168963,
#     "I-PERS": 6.544795900335749,
#     "B-LOC": 9.647564469914041,
#     "I-LOC": 34.896670854271356,
#     "B-MISC": 46.14244186046512,
#     "I-MISC": 69.31441048034934
# }

# # Function to read the dataset and split sentences into tokens and labels
# def read_dataset(file_path):
#     tokens, labels = [], []
#     sentence_tokens, sentence_labels = [], []

#     # Open and read the dataset line by line
#     with open(file_path, "r", encoding="utf-8") as file:
#         for line_num, line in enumerate(file, 1):
#             line = line.strip()
#             # Empty lines indicate the end of a sentence
#             if not line:
#                 if sentence_tokens:
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sentence_tokens, sentence_labels = [], []
#             else:
#                 parts = line.split()
#                 if len(parts) != 2:  # Skip malformed lines
#                     print(f"Skipping malformed line at {line_num}: '{line}'")
#                     continue
#                 token, tag = parts
#                 sentence_tokens.append(token)
#                 try:
#                     sentence_labels.append(label_to_id[tag])
#                 except KeyError:
#                     print(f"Skipping unknown tag '{tag}' at line {line_num}")

#         # Append the last sentence if file does not end with an empty line
#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)

#     return {"tokens": tokens, "labels": labels}

# # Load the training dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split the dataset into 80% training and 20% development sets
# train_tokens, dev_tokens, train_labels, dev_labels = train_test_split(
#     train_data["tokens"], train_data["labels"], test_size=0.2, random_state=42
# )

# # Create Hugging Face Dataset objects
# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels})

# # Tokenize and align labels for the model input
# def tokenize_and_align_labels(example):
#     tokenized_inputs = tokenizer(
#         example["tokens"],
#         padding="max_length",  # Pad sequences to the max length
#         truncation=True,       # Truncate sequences longer than max length
#         is_split_into_words=True,  # Input is split into words
#         max_length=128         # Maximum length of sequences
#     )

#     labels = []
#     for word_ids in tokenized_inputs.word_ids():
#         if word_ids is None:
#             labels.append(-100)  # Ignore tokens added during padding
#         else:
#             labels.append(example["labels"][word_ids])

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# # Apply tokenization and label alignment to the datasets
# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=False)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=False)

# # Display dataset statistics
# num_training_samples = len(train_data["tokens"])
# print(f"Number of training samples: {num_training_samples}")
# print(f"Training set size: {len(train_tokens)} sentences")
# print(f"Development set size: {len(dev_tokens)} sentences")

# # Convert class weights to a tensor for use in loss computation
# class_weights_tensor = torch.tensor(list(class_weights.values())).to(model.device)

# # Define the training arguments
# training_args = TrainingArguments(
#     output_dir="./results",          # Directory to save model checkpoints
#     evaluation_strategy="epoch",    # Evaluate at the end of each epoch
#     logging_strategy="steps",       # Log training progress every few steps
#     logging_steps=100,               # Number of steps between logs
#     learning_rate=7e-5,              # Learning rate for optimizer
#     per_device_train_batch_size=16,  # Training batch size per device
#     per_device_eval_batch_size=16,   # Evaluation batch size per device
#     num_train_epochs=10,             # Number of training epochs
#     weight_decay=0.01,               # Weight decay for regularization
#     save_total_limit=2,              # Limit the number of saved checkpoints
#     save_strategy="epoch",          # Save the best model after each epoch
#     load_best_model_at_end=True,     # Load the best model after training
#     metric_for_best_model="eval_loss",  # Use evaluation loss to pick best model
#     greater_is_better=False,         # Smaller loss is better
#     logging_dir="./logs",           # Directory for logging output
# )

# class WeightedTrainer(Trainer):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         # Ensure the optimizer is initialized
#         if self.optimizer is None:
#             self.optimizer = self.create_optimizer()
        
#         # Initialize linear learning rate scheduler
#         self.scheduler = get_scheduler(
#             name="linear",
#             optimizer=self.optimizer,
#             num_warmup_steps=0,                # Warm-up steps before peak LR
#             num_training_steps=self.args.max_steps  # Total training steps
#         )

#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         outputs = model(**inputs)  # Forward pass
#         logits = outputs.logits    # Extract logits
#         labels = inputs["labels"]  # Extract true labels
        
#         # Define weighted cross-entropy loss
#         loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor, reduction="mean")
#         loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
#         return (loss, outputs) if return_outputs else loss

#     def training_step(self, model, inputs, num_items=None):
#         """
#         Perform a single training step and update the scheduler.
#         """
#         # Compute the loss using the parent's training_step
#         loss = super().training_step(model, inputs, num_items)
        
#         # Update the learning rate scheduler
#         self.scheduler.step()
        
#         return loss

# # Initialize the Trainer with the custom WeightedTrainer class
# trainer = WeightedTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# # Train the model
# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./wojoud2_mitigated_fine_tuned_model")
# tokenizer.save_pretrained("./wojoud2_mitigated_fine_tuned_model")

###########################################

# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from datasets import Dataset
# from sklearn.model_selection import train_test_split
# import torch

# # Define the number of unique labels for NER and the model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

# # Create a mapping from label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Class weights to address class imbalance
# class_weights = {
#     "O": 0.1271266724483935,
#     "I-ORG": 2.6959528315620904,
#     "B-ORG": 3.61689453125,
#     "B-PERS": 6.052127022168963,
#     "I-PERS": 6.544795900335749,
#     "B-LOC": 9.647564469914041,
#     "I-LOC": 34.896670854271356,
#     "B-MISC": 46.14244186046512,
#     "I-MISC": 69.31441048034934
# }

# # Function to read the dataset and split sentences into tokens and labels
# def read_dataset(file_path):
#     tokens, labels = [], []
#     sentence_tokens, sentence_labels = [], []

#     with open(file_path, "r", encoding="utf-8") as file:
#         for line_num, line in enumerate(file, 1):
#             line = line.strip()
#             if not line:
#                 if sentence_tokens:
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sentence_tokens, sentence_labels = [], []
#             else:
#                 parts = line.split()
#                 if len(parts) != 2:
#                     print(f"Skipping malformed line at {line_num}: '{line}'")
#                     continue
#                 token, tag = parts
#                 sentence_tokens.append(token)
#                 try:
#                     sentence_labels.append(label_to_id[tag])
#                 except KeyError:
#                     print(f"Skipping unknown tag '{tag}' at line {line_num}")

#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)

#     return {"tokens": tokens, "labels": labels}

# # Load the training dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split the dataset into training and development sets
# train_tokens, dev_tokens, train_labels, dev_labels = train_test_split(
#     train_data["tokens"], train_data["labels"], test_size=0.2, random_state=42
# )

# # Create Hugging Face Dataset objects
# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels})

# # Tokenize and align labels
# def tokenize_and_align_labels(example):
#     tokenized_inputs = tokenizer(
#         example["tokens"],
#         padding="max_length",
#         truncation=True,
#         is_split_into_words=True,
#         max_length=128
#     )

#     labels = []
#     for word_ids in tokenized_inputs.word_ids():
#         if word_ids is None:
#             labels.append(-100)
#         else:
#             labels.append(example["labels"][word_ids])

#     tokenized_inputs["labels"] = labels
#     return tokenized_inputs

# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=False)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=False)

# # Convert class weights to a tensor
# class_weights_tensor = torch.tensor(list(class_weights.values())).to(model.device)

# # Define the training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     logging_strategy="steps",
#     logging_steps=100,
#     learning_rate=7e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=10,
#     weight_decay=0.01,
#     save_total_limit=2,
#     save_strategy="epoch",
#     load_best_model_at_end=True,
#     metric_for_best_model="eval_loss",
#     greater_is_better=False,
#     logging_dir="./logs",
# )

# class WeightedTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         outputs = model(**inputs)
#         logits = outputs.logits
#         labels = inputs["labels"]
        
#         loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor, reduction="mean")
#         loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
#         return (loss, outputs) if return_outputs else loss

# # Initialize the Trainer
# trainer = WeightedTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# # Train the model
# trainer.train()

# # Save the fine-tuned model and tokenizer
# trainer.save_model("./wojoud2_mitigated_fine_tuned_model")
# tokenizer.save_pretrained("./wojoud2_mitigated_fine_tuned_model")

################################################################################################################
# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from transformers.modeling_outputs import TokenClassifierOutput
# from datasets import Dataset
# from sklearn.model_selection import train_test_split
# import torch
# import torch.nn as nn

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# base_model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels, output_hidden_states=True)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Class weights
# class_weights = torch.tensor([
#     0.1271266724483935,  # O
#     6.052127022168963,  # B-PERS
#     6.544795900335749,  # I-PERS
#     9.647564469914041,  # B-LOC
#     34.896670854271356,  # I-LOC
#     3.61689453125,  # B-ORG
#     2.6959528315620904,  # I-ORG
#     46.14244186046512,  # B-MISC
#     69.31441048034934  # I-MISC
# ])

# # Custom model with adversarial head
# class NERWithAdversarialDebiasing(nn.Module):
#     def __init__(self, base_model, num_sensitive_labels):
#         super().__init__()
#         self.base_model = base_model
#         self.grl = GradientReversalLayer()
#         self.adv_head = nn.Linear(base_model.config.hidden_size, num_sensitive_labels)

#     def forward(self, input_ids, attention_mask, labels=None, sensitive_features=None):
#         outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, output_hidden_states=True)
#         sequence_output = outputs.hidden_states[-1]

#         # Adversarial head
#         reversed_features = self.grl(sequence_output)
#         adv_logits = self.adv_head(reversed_features)

#         loss = None
#         if labels is not None and sensitive_features is not None:
#             # Ensure class weights match device
#             device = input_ids.device
#             weighted_loss_fct = nn.CrossEntropyLoss(weight=class_weights.to(device))
#             main_loss = weighted_loss_fct(outputs.logits.view(-1, num_labels), labels.view(-1))

#             # Compute adversarial loss
#             adv_loss_fct = nn.CrossEntropyLoss()
#             adv_loss = adv_loss_fct(adv_logits.view(-1, num_sensitive_labels), sensitive_features.view(-1))

#             # Combine losses (main task - adversarial debiasing)
#             loss = main_loss - 0.01 * adv_loss  # Experiment with different values here

#         return TokenClassifierOutput(
#             loss=loss,
#             logits=outputs.logits,
#             hidden_states=outputs.hidden_states,
#             attentions=outputs.attentions,
#         )

# class GradientReversalLayer(nn.Module):
#     def __init__(self, lambda_val=1.0):
#         super(GradientReversalLayer, self).__init__()
#         self.lambda_val = lambda_val

#     def forward(self, x):
#         return x

#     def backward(self, grad_output):
#         return -self.lambda_val * grad_output

# # Initialize model with adversarial debiasing
# num_sensitive_labels = len(label_to_id)
# model = NERWithAdversarialDebiasing(base_model, num_sensitive_labels=num_sensitive_labels)

# # Function to read the dataset
# def read_dataset(file_path):
#     tokens, labels, sensitive_features = [], [], []
#     sentence_tokens, sentence_labels, sentence_sensitive = [], [], []

#     with open(file_path, "r", encoding="utf-8") as file:
#         for line in file:
#             line = line.strip()
#             if not line:  # End of a sentence
#                 if sentence_tokens:
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sensitive_features.append(sentence_sensitive)
#                     sentence_tokens, sentence_labels, sentence_sensitive = [], [], []
#             else:
#                 parts = line.split()
#                 token, tag = parts[0], parts[1]
#                 sentence_tokens.append(token)
#                 sentence_labels.append(label_to_id[tag])
#                 sentence_sensitive.append(label_to_id[tag])

#         # Add the last sentence
#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)
#             sensitive_features.append(sentence_sensitive)

#     return {"tokens": tokens, "labels": labels, "sensitive_features": sensitive_features}

# # Load dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split into train and dev sets
# train_tokens, dev_tokens, train_labels, dev_labels, train_sensitive, dev_sensitive = train_test_split(
#     train_data["tokens"], train_data["labels"], train_data["sensitive_features"], test_size=0.2, random_state=42
# )

# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels, "sensitive_features": train_sensitive})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels, "sensitive_features": dev_sensitive})

# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(
#         examples["tokens"],
#         truncation=True,
#         padding="max_length",  # Or "longest" if using dynamic padding
#         max_length=512,
#         is_split_into_words=True,
#     )

#     labels = []
#     sensitive_features = []
#     for i, label in enumerate(examples["labels"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         aligned_labels = []
#         aligned_sensitive_features = []
#         previous_word_id = None
#         for word_id in word_ids:
#             if word_id is None:
#                 aligned_labels.append(-100)  # Ignore special tokens like padding
#                 aligned_sensitive_features.append(-100)  # Ignore special tokens like padding
#             elif word_id != previous_word_id:
#                 aligned_labels.append(label[word_id])  # Align labels to the word
#                 aligned_sensitive_features.append(examples["sensitive_features"][i][word_id])  # Align sensitive features to the word
#             else:
#                 aligned_labels.append(-100)  # Ignore sub-word tokens
#                 aligned_sensitive_features.append(-100)  # Ignore sub-word tokens
#             previous_word_id = word_id
#         labels.append(aligned_labels)
#         sensitive_features.append(aligned_sensitive_features)

#     tokenized_inputs["labels"] = labels
#     tokenized_inputs["sensitive_features"] = sensitive_features
#     return tokenized_inputs

# # Tokenize the datasets
# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=True)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=True)

# # Training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     logging_dir="./logs",
#     logging_steps=100,
#     learning_rate=7e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=10,
#     weight_decay=0.01,
#     save_total_limit=2,
# )

# # Trainer class
# class AdversarialTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         labels = inputs.pop("labels")
#         sensitive_features = inputs.pop("sensitive_features")
#         outputs = model(**inputs, labels=labels, sensitive_features=sensitive_features)
#         return (outputs.loss, outputs) if return_outputs else outputs.loss

# trainer = AdversarialTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# # Train the model
# trainer.train()

# # Save the model
# trainer.save_model("./wojoud_adversarial_model")
# tokenizer.save_pretrained("./wojoud_adversarial_model")

################################################################################################################
# from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
# from transformers.modeling_outputs import TokenClassifierOutput
# from datasets import Dataset
# from sklearn.model_selection import train_test_split
# import torch
# import torch.nn as nn
# from torch.autograd import Function

# # Define the number of unique labels for NER and model name
# num_labels = 9
# model_name = "aubmindlab/bert-base-arabertv2"

# # Load tokenizer and model
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# base_model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels, output_hidden_states=True)

# # Create a mapping for the label tags to integer IDs
# label_to_id = {
#     "O": 0,
#     "B-PERS": 1,
#     "I-PERS": 2,
#     "B-LOC": 3,
#     "I-LOC": 4,
#     "B-ORG": 5,
#     "I-ORG": 6,
#     "B-MISC": 7,
#     "I-MISC": 8
# }

# # Class weights
# class_weights = torch.tensor([
#     0.1271266724483935,  # O
#     6.052127022168963,  # B-PERS
#     6.544795900335749,  # I-PERS
#     9.647564469914041,  # B-LOC
#     34.896670854271356,  # I-LOC
#     3.61689453125,  # B-ORG
#     2.6959528315620904,  # I-ORG
#     46.14244186046512,  # B-MISC
#     69.31441048034934  # I-MISC
# ])

# # Gradient Reversal Layer implementation
# class GradientReversalFunction(Function):
#     @staticmethod
#     def forward(ctx, x, lambda_val):
#         ctx.lambda_val = lambda_val
#         return x.clone()

#     @staticmethod
#     def backward(ctx, grad_output):
#         lambda_val = ctx.lambda_val
#         return -lambda_val * grad_output, None

# class GradientReversalLayer(nn.Module):
#     def __init__(self, lambda_val=1.0):
#         super(GradientReversalLayer, self).__init__()
#         self.lambda_val = lambda_val

#     def forward(self, x):
#         return GradientReversalFunction.apply(x, self.lambda_val)

# # Custom model with adversarial head
# class NERWithAdversarialDebiasing(nn.Module):
#     def __init__(self, base_model, num_sensitive_labels, lambda_val=0.01):
#         super().__init__()
#         self.base_model = base_model
#         self.grl = GradientReversalLayer(lambda_val=lambda_val)
#         self.adv_head = nn.Linear(base_model.config.hidden_size, num_sensitive_labels)

#     def forward(self, input_ids, attention_mask, labels=None, sensitive_features=None):
#         outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, output_hidden_states=True)
#         sequence_output = outputs.hidden_states[-1]

#         # Adversarial head
#         reversed_features = self.grl(sequence_output)
#         adv_logits = self.adv_head(reversed_features)

#         loss = None
#         if labels is not None and sensitive_features is not None:
#             device = input_ids.device
#             weighted_loss_fct = nn.CrossEntropyLoss(weight=class_weights.to(device))
#             main_loss = weighted_loss_fct(outputs.logits.view(-1, num_labels), labels.view(-1))

#             adv_loss_fct = nn.CrossEntropyLoss()
#             adv_loss = adv_loss_fct(adv_logits.view(-1, num_sensitive_labels), sensitive_features.view(-1))

#             # Combine losses (main task + adversarial debiasing)
#             loss = main_loss - 0.005 * adv_loss

#         return TokenClassifierOutput(
#             loss=loss,
#             logits=outputs.logits,
#             hidden_states=outputs.hidden_states,
#             attentions=outputs.attentions,
#         )

# # Initialize model with adversarial debiasing
# num_sensitive_labels = len(label_to_id)
# model = NERWithAdversarialDebiasing(base_model, num_sensitive_labels=num_sensitive_labels, lambda_val=0.01)

# # Function to read the dataset
# def read_dataset(file_path):
#     tokens, labels, sensitive_features = [], [], []
#     sentence_tokens, sentence_labels, sentence_sensitive = [], [], []

#     with open(file_path, "r", encoding="utf-8") as file:
#         for line in file:
#             line = line.strip()
#             if not line:  # End of a sentence
#                 if sentence_tokens:
#                     tokens.append(sentence_tokens)
#                     labels.append(sentence_labels)
#                     sensitive_features.append(sentence_sensitive)
#                     sentence_tokens, sentence_labels, sentence_sensitive = [], [], []
#             else:
#                 parts = line.split()
#                 token, tag = parts[0], parts[1]
#                 sentence_tokens.append(token)
#                 sentence_labels.append(label_to_id[tag])
#                 sentence_sensitive.append(label_to_id[tag])

#         if sentence_tokens:
#             tokens.append(sentence_tokens)
#             labels.append(sentence_labels)
#             sensitive_features.append(sentence_sensitive)

#     return {"tokens": tokens, "labels": labels, "sensitive_features": sensitive_features}

# # Load dataset
# train_data = read_dataset("train_wojoud.txt")

# # Split into train and dev sets
# train_tokens, dev_tokens, train_labels, dev_labels, train_sensitive, dev_sensitive = train_test_split(
#     train_data["tokens"], train_data["labels"], train_data["sensitive_features"], test_size=0.2, random_state=42
# )

# train_dataset = Dataset.from_dict({"tokens": train_tokens, "labels": train_labels, "sensitive_features": train_sensitive})
# dev_dataset = Dataset.from_dict({"tokens": dev_tokens, "labels": dev_labels, "sensitive_features": dev_sensitive})

# # Tokenize and align labels
# def tokenize_and_align_labels(examples):
#     tokenized_inputs = tokenizer(
#         examples["tokens"],
#         truncation=True,
#         padding="max_length",
#         max_length=512,
#         is_split_into_words=True,
#     )

#     labels, sensitive_features = [], []
#     for i, label in enumerate(examples["labels"]):
#         word_ids = tokenized_inputs.word_ids(batch_index=i)
#         aligned_labels = []
#         aligned_sensitive_features = []
#         previous_word_id = None
#         for word_id in word_ids:
#             if word_id is None:
#                 aligned_labels.append(-100)
#                 aligned_sensitive_features.append(-100)
#             elif word_id != previous_word_id:
#                 aligned_labels.append(label[word_id])
#                 aligned_sensitive_features.append(examples["sensitive_features"][i][word_id])
#             else:
#                 aligned_labels.append(-100)
#                 aligned_sensitive_features.append(-100)
#             previous_word_id = word_id
#         labels.append(aligned_labels)
#         sensitive_features.append(aligned_sensitive_features)

#     tokenized_inputs["labels"] = labels
#     tokenized_inputs["sensitive_features"] = sensitive_features
#     return tokenized_inputs

# train_dataset = train_dataset.map(tokenize_and_align_labels, batched=True)
# dev_dataset = dev_dataset.map(tokenize_and_align_labels, batched=True)

# # Training arguments
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     logging_dir="./logs",
#     logging_steps=100,
#     learning_rate=9e-5,
#     per_device_train_batch_size=16,
#     per_device_eval_batch_size=16,
#     num_train_epochs=10,
#     weight_decay=0.01,
#     save_total_limit=2,
# )

# # Trainer class
# class AdversarialTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # Add **kwargs to handle unexpected arguments
#         labels = inputs.pop("labels")
#         sensitive_features = inputs.pop("sensitive_features")
#         outputs = model(**inputs, labels=labels, sensitive_features=sensitive_features)
#         return (outputs.loss, outputs) if return_outputs else outputs.loss

# trainer = AdversarialTrainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=dev_dataset,
# )

# # Train the model
# trainer.train()

# # Save the model
# trainer.save_model("./wojoud_adversarial_model1")
# tokenizer.save_pretrained("./wojoud_adversarial_model1")
