from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.utils.data import DataLoader, random_split
from transformers import AdamW
from tqdm import tqdm
import torch
from Tokenization import tokenized_dataset

#print(tokenized_dataset[3])  # Print the single entry in the dataset


# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv2")

# Define your labels
labels = ["B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC", "O"]

# Create the mapping
label_to_id = {label: i for i, label in enumerate(labels)}
id_to_label = {i: label for i, label in enumerate(labels)}

# Load the model
model = AutoModelForTokenClassification.from_pretrained("aubmindlab/bert-base-arabertv2", num_labels=len(label_to_id))

# Split the dataset into training and validation sets (e.g., 80-20 split)
train_size = int(0.8 * len(tokenized_dataset))
val_size = len(tokenized_dataset) - train_size
train_dataset, val_dataset = random_split(tokenized_dataset, [train_size, val_size])

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

# Set up the optimizer
optimizer = AdamW(model.parameters(), lr=5e-5)

# Move model to the appropriate device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Training loop
for epoch in range(3):  # Adjust number of epochs as needed
    model.train()
    for batch in tqdm(train_loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}/{3} - Loss: {loss.item()}")

# After training, you can evaluate on the validation set


