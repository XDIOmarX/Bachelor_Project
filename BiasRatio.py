from collections import Counter
import pandas as pd

def read_dataset(file_path):
    """
    Reads a dataset and counts entity tags.
    """
    entity_counts = Counter()
    with open(file_path, 'r', encoding='utf-8') as file:  # Specify UTF-8 encoding
        for line in file:
            line = line.strip()
            if line:  # Ignore empty lines
                _, tag = line.split()
                entity_counts[tag] += 1
    return entity_counts

def calculate_bias_ratios(train_counts, test_counts):
    """
    Calculate bias ratios for entity types.
    """
    all_entity_types = set(train_counts.keys()).union(test_counts.keys())
    results = []
    for entity_type in sorted(all_entity_types):
        train_count = train_counts.get(entity_type, 0)
        test_count = test_counts.get(entity_type, 0)
        bias_ratio = test_count / train_count if train_count > 0 else float('inf')
        results.append((entity_type, train_count, test_count, round(bias_ratio, 4)))
    return results

# File paths for training and testing datasets
train_file_path = 'cleananercorp_TRAIN.txt'
test_file_path = 'cleananercorp_TEST.txt'

# Read datasets
train_counts = read_dataset(train_file_path)
test_counts = read_dataset(test_file_path)

# Calculate bias ratios
bias_ratios = calculate_bias_ratios(train_counts, test_counts)

# Sort the results by Bias Ratio in descending order
sorted_bias_ratios = sorted(bias_ratios, key=lambda x: x[3], reverse=True)

# Print the sorted results
print("Entity Type\tTraining Count\tTest Count\tBias Ratio")
for entity_type, train_count, test_count, bias_ratio in sorted_bias_ratios:
    print(f"{entity_type}\t{train_count}\t{test_count}\t{bias_ratio}")
