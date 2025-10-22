from transformers import BertForTokenClassification, BertTokenizerFast
import torch

# Load fine-tuned model and tokenizer
model_name = "./fine_tuned_model_with_weights_and_fairness"  # Path to your fine-tuned model
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertForTokenClassification.from_pretrained(model_name)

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
def extract_named_entities(sentence, model, tokenizer, label_map):
    # Tokenize the input sentence with word alignment
    inputs = tokenizer(sentence, return_tensors="pt", is_split_into_words=False, truncation=True)
    word_ids = inputs.word_ids(batch_index=0)  # Align token predictions with words

    # Get model predictions
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract logits and predict the label for each token
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=2).squeeze().tolist()

    # Decode tokens and align predictions
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze())
    named_entities = []
    current_word = ""
    current_label = None

    for token, prediction, word_id in zip(tokens, predictions, word_ids):
        if word_id is None:  # Skip special tokens like [CLS] and [SEP]
            continue

        # Merge subwords back into the current word
        if token.startswith("##"):
            current_word += token[2:]  # Remove "##" and append
        else:
            # Add the previous word and its label if it exists
            if current_word and current_label:
                named_entities.append((current_word, current_label))
            current_word = token  # Start a new word
            current_label = label_map.get(prediction, "O")

        # Update the current label if it is part of the same entity
        if current_label.startswith("I-") and named_entities and named_entities[-1][1] == current_label.split("-")[1]:
            current_label = named_entities[-1][1]  # Keep the previous entity type

    # Add the last word if it has an entity label
    if current_word and current_label:
        named_entities.append((current_word, current_label))

    return named_entities

# Example Arabic sentence
arabic_sentence = "احمد ذهب إلى باريس ."

# Extract named entities
entities = extract_named_entities(arabic_sentence, model, tokenizer, label_map)


# Print results
print("Named Entities:", entities)


