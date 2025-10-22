# import pandas as pd
# import random  
# from sklearn.utils import resample

# # Function to load and clean dataset
# def load_clean_data(file_path):
#     # Read the file line by line to ensure only rows with two columns are kept
#     rows = []
#     with open(file_path, 'r', encoding='utf-8') as file:
#         for line in file:
#             tokens = line.strip().split()
#             # Only keep rows with exactly 2 columns
#             if len(tokens) == 2:
#                 rows.append(tokens)
    
#     # Create DataFrame from cleaned data
#     return pd.DataFrame(rows, columns=['Word', 'Tag'])

# # Load and clean the dataset
# file_path = 'cleananercorp_TRAIN.txt'  # Replace with your actual file path
# data = load_clean_data(file_path)

# # Separate "O" and entity tags
# data_O = data[data['Tag'] == 'O']
# data_entities = data[data['Tag'] != 'O']

# # Downsample the "O" tag
# downsample_size = int(len(data_entities) * 1.5)  # Adjust as needed
# data_O_downsampled = resample(data_O, replace=False, n_samples=downsample_size, random_state=42)

# # Combine downsampled "O" with entity tags
# data_balanced = pd.concat([data_O_downsampled, data_entities])

# # Replacement options for underrepresented tags in Arabic
# replacements = {
#     'B-LOC': ['القاهرة', 'بيروت', 'دمشق'],  # Arabic locations
#     'I-LOC': ['الإسكندرية', 'طرابلس'],      # Arabic locations
#     'B-PERS': ['علي', 'سارة', 'عمر'],         # Arabic persons
#     'I-PERS': ['أحمد', 'فاطمة'],              # Arabic persons
#     'B-ORG': ['اليونسكو', 'منظمة الصحة العالمية', 'الأمم المتحدة'],  # Arabic organizations
#     'I-ORG': ['لجنة', 'قسم'],                  # Arabic organizations
#     'B-MISC': ['الأولمبياد', 'مهرجان'],       # Arabic miscellaneous
#     'I-MISC': ['ألعاب', 'فعاليات']             # Arabic miscellaneous
# }

# # Define underrepresented tags
# underrepresented_tags = replacements.keys()

# # Generate new unique rows for underrepresented tags without duplication
# new_rows = []

# for tag in underrepresented_tags:
#     tag_data = data_balanced[data_balanced['Tag'] == tag]
    
#     for _, row in tag_data.iterrows():
#         # Replace the entity with a random example from replacements
#         new_word = random.choice(replacements[tag])
#         new_rows.append({'Word': new_word, 'Tag': tag})

# # Convert new rows to DataFrame and add them to the dataset
# new_data = pd.DataFrame(new_rows)
# data_balanced_final = pd.concat([data_balanced, new_data])

# # Shuffle the final dataset
# data_balanced_final = data_balanced_final.sample(frac=1, random_state=42).reset_index(drop=True)

# # Save the final balanced dataset
# data_balanced_final.to_csv('balanced_anercorp_TRAIN.txt', sep=' ', index=False, header=False)

# print("Balanced dataset saved as 'balanced_anercorp_TRAIN.txt'")

############################################################################################################
# import pandas as pd
# from sklearn.utils import resample
# import random

# # Function to load and clean dataset
# def load_clean_data(file_path):
#     rows = []
#     with open(file_path, 'r', encoding='utf-8') as file:
#         for line in file:
#             tokens = line.strip().split()
#             if len(tokens) == 2:
#                 rows.append(tokens)
#     return pd.DataFrame(rows, columns=['Word', 'Tag'])

# # Load and clean the dataset
# file_path = 'balanced_anercorp_TRAIN.txt'  # Replace with your actual file path
# data = load_clean_data(file_path)

# # Separate "O" and entity tags
# data_O = data[data['Tag'] == 'O']
# data_entities = data[data['Tag'] != 'O']

# # Check sizes of the datasets
# print(f"Size of data_O: {len(data_O)}")
# print(f"Size of data_entities: {len(data_entities)}")

# # Further downsample the "O" tag
# further_downsample_size = min(int(len(data_entities) * 1.2), len(data_O))
# data_O_downsampled = resample(data_O, replace=False, n_samples=further_downsample_size, random_state=42)

# # Combine downsampled "O" with entity tags
# data_balanced = pd.concat([data_O_downsampled, data_entities])

# # Define replacements for underrepresented "I-LOC" and "I-MISC" in Arabic
# extra_replacements = {
#     'I-LOC': ['الجيزة', 'مراكش', 'القدس'],  # Arabic locations
#     'I-MISC': ['رياضة', 'معرض', 'مهرجان']   # Arabic miscellaneous terms
# }

# # Generate new unique examples for "I-LOC" and "I-MISC"
# new_rows = []

# for tag, examples in extra_replacements.items():
#     tag_data = data_balanced[data_balanced['Tag'] == tag]
    
#     for _, row in tag_data.iterrows():
#         new_word = random.choice(examples)
#         new_rows.append({'Word': new_word, 'Tag': tag})

# # Convert new rows to DataFrame and add them to the dataset
# extra_data = pd.DataFrame(new_rows)
# data_balanced_final = pd.concat([data_balanced, extra_data])

# # Shuffle the final dataset
# data_balanced_final = data_balanced_final.sample(frac=1, random_state=42).reset_index(drop=True)

# # Save the final balanced dataset
# data_balanced_final.to_csv('balanced_anercorp_TRAIN_final.txt', sep=' ', index=False, header=False)

# print("Final balanced dataset saved as 'balanced_anercorp_TRAIN_final.txt'")

#############################################################################################################

# import pandas as pd
# import random  
# from sklearn.utils import resample

# # Function to load and clean dataset
# def load_clean_data(file_path):
#     rows = []
#     with open(file_path, 'r', encoding='utf-8') as file:
#         for line in file:
#             tokens = line.strip().split()
#             if len(tokens) == 2:
#                 rows.append(tokens)
#     return pd.DataFrame(rows, columns=['Word', 'Tag'])

# # Load and clean the dataset
# file_path = 'balanced_anercorp_TRAIN_final.txt'  # Replace with your actual file path
# data = load_clean_data(file_path)

# # Separate "O" and entity tags
# data_O = data[data['Tag'] == 'O']
# data_entities = data[data['Tag'] != 'O']

# # Calculate maximum size for balancing
# max_size = max(data_entities['Tag'].value_counts().max(), len(data_O))

# # Up-sample "O" if necessary
# if len(data_O) < max_size:
#     data_O_upsampled = resample(data_O, replace=True, n_samples=max_size, random_state=42)
# else:
#     data_O_upsampled = data_O

# # Downsample entity tags to the maximum size
# data_entities_balanced = []
# for tag in data_entities['Tag'].unique():
#     tag_data = data_entities[data_entities['Tag'] == tag]
#     if len(tag_data) < max_size:
#         tag_data = resample(tag_data, replace=True, n_samples=max_size, random_state=42)
#     else:
#         tag_data = resample(tag_data, replace=False, n_samples=max_size, random_state=42)
#     data_entities_balanced.append(tag_data)

# # Combine downsampled entity tags and upsampled "O"
# data_balanced = pd.concat([data_O_upsampled] + data_entities_balanced)

# # Replacement options for underrepresented tags in Arabic
# replacements = {
#     'B-LOC': ['القاهرة', 'بيروت', 'دمشق'],  # Arabic locations
#     'I-LOC': ['الإسكندرية', 'طرابلس'],      # Arabic locations
#     'B-PERS': ['علي', 'سارة', 'عمر'],         # Arabic persons
#     'I-PERS': ['أحمد', 'فاطمة'],              # Arabic persons
#     'B-ORG': ['اليونسكو', 'منظمة الصحة العالمية', 'الأمم المتحدة'],  # Arabic organizations
#     'I-ORG': ['لجنة', 'قسم'],                  # Arabic organizations
#     'B-MISC': ['الأولمبياد', 'مهرجان'],       # Arabic miscellaneous
#     'I-MISC': ['ألعاب', 'فعاليات']             # Arabic miscellaneous
# }

# # Define underrepresented tags
# underrepresented_tags = replacements.keys()

# # Generate new unique rows for underrepresented tags without duplication
# new_rows = []

# for tag in underrepresented_tags:
#     tag_data = data_balanced[data_balanced['Tag'] == tag]
    
#     for _, row in tag_data.iterrows():
#         new_word = random.choice(replacements[tag])
#         new_rows.append({'Word': new_word, 'Tag': tag})

# # Convert new rows to DataFrame and add them to the dataset
# new_data = pd.DataFrame(new_rows)
# data_balanced_final = pd.concat([data_balanced, new_data])

# # Shuffle the final dataset
# data_balanced_final = data_balanced_final.sample(frac=1, random_state=42).reset_index(drop=True)

# # Save the final balanced dataset
# data_balanced_final.to_csv('balanced_anercorp_TRAIN.txt', sep=' ', index=False, header=False)

# print("Balanced dataset saved as 'balanced_anercorp_TRAIN.txt'")

########################################################################################################

# # Load the dataset from the provided file
# input_file_path = 'cleananercorp_TRAIN.txt'
# # Update the filtering code to include sentences with at least a minimum number of entity tags
# # Define the minimum entity tag count for inclusion
# min_entity_count = 3

# # Reinitialize the list for storing sentences
# filtered_sentences = []

# # Open and read the input file
# with open(input_file_path, 'r', encoding='utf-8') as file:
#     current_sentence = []  # Temporary list for constructing each sentence
#     entity_count = 0       # Counter for entity tags (B-LOC, I-LOC, B-ORG, I-ORG, etc.)
    
#     # Process each line
#     for line in file:
#         # Check if line is non-empty (represents a word and tag pair)
#         if line.strip():
#             word, tag = line.strip().split()  # Extract word and tag
#             current_sentence.append((word, tag))  # Add to current sentence

#             # Count entity tags (excluding "O" tags)
#             if tag != "O":
#                 entity_count += 1
                
#         # Empty line or period indicates end of sentence
#         if not line.strip() or tag == ".":
#             # Append sentence if it has at least the minimum required entity tags
#             if entity_count >= min_entity_count:
#                 filtered_sentences.append(current_sentence)
            
#             # Reset for next sentence
#             current_sentence = []
#             entity_count = 0

# # Write the filtered sentences to a new file
# updated_output_file_path = 'test.txt'
# with open(updated_output_file_path, 'w', encoding='utf-8') as file:
#     for sentence in filtered_sentences:
#         for word, tag in sentence:
#             file.write(f"{word}\t{tag}\n")
#         file.write("\n")  # Add a newline after each sentence

# updated_output_file_path

########################################################################

import random

# Define input and output file paths
input_file_path = 'cleananercorp_TRAIN.txt'  # Replace with your actual input file path
output_file_path = 'test1.txt'  # Replace with your desired output file path

# Define Arabic placeholders for entity tags
entity_tags = {
    "B-LOC": "مدينة",  # "city"
    "I-LOC": "منطقة",  # "area"
    "B-ORG": "مؤسسة",  # "organization"
    "I-ORG": "قسم",   # "department"
    "B-PERS": "اسم",   # "person name"
    "I-PERS": "العائلة",  # "last name"
    "B-MISC": "حدث",  # "event"
    "I-MISC": "صفة"   # "descriptor"
}

# Arabic contextual replacements for 'O' tags
o_replacements = ["أعلن", "خطط", "توقع", "مؤخراً", "سيقوم", "تنفيذ", "يهدف"]  # e.g., "announced", "plans", etc.

def transform_sentence(sentence):
    """
    Transform a sentence by replacing 'O' tags with Arabic contextual words
    and by making slight changes to existing entity tags to produce a new sentence.
    """
    new_sentence = []
    for word, tag in sentence:
        if tag == "O":
            # Randomly replace some 'O' tags with contextual Arabic words for variation
            if random.random() < 0.4:  # 40% chance to replace 'O' with a word
                new_sentence.append((random.choice(o_replacements), "O"))
            else:
                new_sentence.append((word, tag))
        elif tag in entity_tags:
            # Replace entities with placeholders in Arabic to create a new context
            new_sentence.append((entity_tags[tag], tag))
        else:
            new_sentence.append((word, tag))
    return new_sentence

# Read and transform each sentence from the input file
generated_sentences = []
# Function to clean surrogate characters from a string
def clean_surrogates(text):
    return text.encode('utf-8', 'surrogateescape').decode('utf-8', 'ignore')

# Read and process each line, cleaning surrogate characters as needed
with open(input_file_path, 'r', encoding='utf-8', errors='surrogateescape') as file:
    current_sentence = []
    
    for line in file:
        line = clean_surrogates(line)  # Remove any surrogate characters
        if line.strip():  # Non-empty line indicates word-tag pair
            word, tag = line.strip().split()
            current_sentence.append((word, tag))
        else:
            if current_sentence:
                new_sentence = transform_sentence(current_sentence)
                generated_sentences.append(new_sentence)
            current_sentence = []

# Write the cleaned and generated sentences
with open(output_file_path, 'w', encoding='utf-8') as file:
    for sentence in generated_sentences:
        for word, tag in sentence:
            file.write(f"{word}\t{tag}\n")
        file.write("\n")


###########################################################################################

#         # Define the input and output file paths
# input_file_path = 'cleanaercorp_TRAIN.txt'
# output_file_path = 'test3.txt'

# # Function to format the dataset
# def format_dataset(input_path, output_path):
#     with open(input_path, 'r', encoding='utf-8') as infile, open(output_path, 'w', encoding='utf-8') as outfile:
#         for line in infile:
#             stripped_line = line.rstrip()  # Strip trailing whitespace only
            
#             if stripped_line:  # If the line is not empty
#                 parts = stripped_line.split()  # Split the line into parts
#                 # Ensure there's exactly one space between the word and the entity tag
#                 if len(parts) >= 2:  # Ensure there are at least two parts
#                     formatted_line = f"{parts[0]} {parts[1]}"  # Format word and tag
#                     outfile.write(formatted_line + '\n')  # Write the formatted line
#             else:
#                 # Write an empty line for the end of a sentence
#                 outfile.write('\n')

# # Call the function to format the dataset
# format_dataset(input_file_path, output_file_path)

# print("Dataset formatted successfully.")


# from transformers import pipeline

# # Load a generative model
# generator = pipeline('text-generation', model='gpt2')

# # Generate new sentences based on a prompt
# prompt = "في عام 2024"
# new_sentences = generator(prompt, max_length=50, num_return_sequences=5)

# # Print generated sentences
# for i, sentence in enumerate(new_sentences):
#     print(f"Sentence {i+1}: {sentence['generated_text']}")

# import torch
# print(torch.cuda.is_available())  # Should return True if GPU is available
# print(torch.version.cuda    )          # Should return '12.6'
# print(torch.__version__)           # Check the version of PyTorch
# import random
# import re

# # Sample words for entities
# people_first = ["محمد", "أحمد", "علي", "سارة", "فاطمة", "عائشة", "حسن", "مريم"]
# people_last = ["العلي", "البشير", "السيد", "عبدالله", "الرشيد", "الصغير", "المحمدي"]
# locations = ["دبي", "القاهرة", "الرياض", "الشارقة", "جدة", "دمشق", "بيروت", "المنامة"]
# organizations = ["الاتحاد", "الشركة", "الجامعة", "المستشفى", "البنك", "المؤسسة", "النادي", "المجمع"]
# miscellaneous = ["التكنولوجيا", "الطاقة", "السياحة", "الصحة", "التعليم", "الأمن", "العلوم"]

# # Define sentence templates with placeholders
# templates = [
#     "{person} زار {location} لحضور مؤتمر عن {misc}.",
#     "اجتمع {person} في {organization} لمناقشة قضايا {misc}.",
#     "شارك {person} من {organization} في فعالية بمدينة {location}.",
#     "أعلن {organization} في {location} عن مشروع يتعلق بـ {misc}.",
#     "{person} يخطط لزيارة {location} لتعزيز العلاقات مع {organization}.",
#     "أطلقت {organization} حملة توعية حول {misc} في {location}.",
#     "{organization} أقامت ندوة بحضور {person} حول {misc}.",
# ]

# # Function to remove surrogate characters
# def remove_surrogates(text):
#     return re.sub(r'[\ud800-\udfff]', '', text)

# # Function to create tagged sentence
# def generate_tagged_sentence():
#     template = random.choice(templates)
    
#     # Select entities and tag them
#     person = f"{random.choice(people_first)} B-PERS\n{random.choice(people_last)} I-PERS"
#     location = f"{random.choice(locations)} B-LOC"
#     organization = f"{random.choice(organizations)} B-ORG"
#     misc = f"{random.choice(miscellaneous)} B-MISC"
    
#     # Insert tagged entities into the template
#     sentence = template.format(person=person, location=location, organization=organization, misc=misc)

#     # Remove any surrogate characters from the sentence
#     sentence = remove_surrogates(sentence)
    
#     # Debugging: Print the sentence to check for issues
#     print(f"Generated sentence: {repr(sentence)}")

#     # Replace words with tags and add minimal "O" tags for connectors
#     words = sentence.split()
#     tagged_sentence = []
#     for word in words:
#         if word in [person.split()[0], location.split()[0], organization.split()[0], misc.split()[0]]:
#             tagged_sentence.extend([line for line in word.split("\n")])
#         else:
#             tagged_sentence.append(f"{word} O")
    
#     return "\n".join(tagged_sentence) + "\n\n"

# # Generate dataset
# try:
#     with open("generated_dataset.txt", "w", encoding="utf-8") as f:
#         for _ in range(70000):
#             sentence = generate_tagged_sentence()
#             f.write(sentence)
# except Exception as e:
#     print(f"An error occurred: {e}")
import random

# Define some sample words and their associated tags
entities = {
    "B-PERS": ["الملك", "رئيس", "وزير"],
    "I-PERS": ["عبدالله", "الحكومة", "الداخلية"],
    "B-LOC": ["الرياض", "تونس", "جدة", "القاهرة"],
    "I-LOC": ["الأوسط", "الشرقية"],
    "B-ORG": ["الشركة", "الاتحاد", "مجلس"],
    "I-ORG": ["الوطنية", "الدولي", "العربي"],
    "B-MISC": ["الشرق", "الأوروبية"],
    "I-MISC": ["المتوسطة", "الدولية"],
    "O": ["زار", "في", "مع", "عن", "تم", "من", "جميع"]
}

# Function to generate a sentence with tags
def generate_sentence():
    sentence = []
    sentence_length = random.randint(5, 15)  # Random sentence length
    
    # Create a sentence by randomly selecting entities and tags
    for _ in range(sentence_length):
        tag = random.choice(list(entities.keys()))
        word = random.choice(entities[tag])
        sentence.append(f"{word} {tag}")
    
    return "\n".join(sentence) + " . O\n"  # Append period at end of sentence

# Generate 10 sentences
for _ in range(10):
    print(generate_sentence())
    print()  # Separate sentences with a blank line
