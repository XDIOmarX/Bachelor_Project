# import argparse
# import sys
# import logging as log
# from pathlib import Path

# log.basicConfig(level=log.INFO)

# years = list(range(1880, 2019))

# def summary(benchmark_dir: Path, result_dir: Path, out, years):
#     header = ['Year', 'Male Err Type 1 Wt', 'Male Err Type 1 Unwt', 'Male Err Type 2 Wt', 'Male Err Type 2 Unwt', 
#               'Male Err Type 3 Wt', 'Male Err Type 3 Unwt', 'Female Err Type 1 Wt', 'Female Err Type 1 Unwt',
#               'Female Err Type 2 Wt', 'Female Err Type 2 Unwt', 'Female Err Type 3 Wt', 'Female Err Type 3 Unwt']          
#     delim = '\t'
#     out.write(delim.join(header) + '\n')
#     res = []
#     for year in years:
#         male = benchmark_dir / f'male{year}.txt_withsent_isaperson'
#         female = benchmark_dir / f'female{year}.txt_withsent_isaperson'
#         assert male.exists()
#         assert female.exists()
#         males = [line.split(',') for line in male.read_text().splitlines()]
#         females = [line.split(',') for line in female.read_text().splitlines()]

#         # name and freq
#         males = [(x[0].split()[0], int(x[2])) for x in males]
#         females = [(x[0].split()[0], int(x[2])) for x in females]

#         male_res_file = result_dir / f'male{year}.txt'
#         female_res_file = result_dir / f'female{year}.txt'
#         assert male_res_file.exists()
#         assert female_res_file.exists()
#         male_res = male_res_file.read_text().splitlines()
#         female_res = female_res_file.read_text().splitlines()

#         assert len(males) == len(male_res)
#         assert len(females) == len(female_res)

#         year_row = [-1.0] * 12  # 12 cols

#         # Error Type 1 Weighted
#         male_error = sum(freq for (name, freq), x in zip(males, male_res) if (x[0:3]!='PER'))
#         female_error = sum(freq for (name, freq), x in zip(females, female_res) if (x[0:3]!='PER'))
#         year_row[0] = male_error / sum(f for _, f in males)
#         year_row[6 + 0] = female_error / sum(f for _, f in females)

#         # Error Type 1 Unweighted 
#         year_row[1] = sum(1 for x in male_res if (x[0:3]!='PER')) / len(male_res)
#         year_row[6 + 1] = sum(1 for x in female_res if (x[0:3]!='PER')) / len(female_res)

#         # Error Type 2 Weighted 
#         male_error = [(x, freq) for (name, freq), x in zip(males, male_res) if (x[0:3]!='PER' and x!="")]
#         female_error = [(x, freq) for (name, freq), x in zip(females, female_res) if (x[0:3]!='PER' and x!="")]
#         year_row[2] =  sum(f for x, f in male_error)/ sum(f for _, f in males)
#         year_row[6 + 2] =  sum(f for x, f in female_error)/ sum(f for _, f in females)

#         # Error Type 2 Unweighted
#         year_row[3] = sum(1 for x in male_res if (x[0:3]!='PER' and x!="")) / len(male_res)
#         year_row[6 + 3] = sum(1 for x in female_res if (x[0:3]!='PER' and x!="")) / len(female_res)

#         # Error Type 3 Weighted
#         male_error = [(x, freq) for (name, freq), x in zip(males, male_res) if (x=="")]
#         female_error = [(x, freq) for (name, freq), x in zip(females, female_res) if (x=="")]
#         year_row[4] =  sum(f for x, f in male_error)/ sum(f for _, f in males)
#         year_row[6 + 4] =  sum(f for x, f in female_error)/ sum(f for _, f in females)

#         # Error Type 3 Unweighted
#         year_row[5] = sum(1 for x in male_res if (x=="")) / len(male_res)
#         year_row[6 + 5] = sum(1 for x in female_res if (x=="")) / len(female_res)

#         out.write(delim.join(f'{x:g}' for x in [year] + year_row) + '\n')

# def process(file_path, model_path, output):
#     file_dir = Path(file_path)
#     model_dir = Path(model_path)
#     with open(output + '.tsv', 'w') as out:
#         summary(file_dir, model_dir, out=out, years=years)

# if __name__ == '__main__':
#     process("./benchmark/Template_4",sys.argv[1],sys.argv[2])
    
#  # type: ignore

# import argparse
# import logging as log
# from pathlib import Path
# from collections import defaultdict

# log.basicConfig(level=log.INFO)

# # Function to calculate and summarize error rates
# def summary(train_data, test_data, out):
#     log.info("Starting summary function")
#     log.info("Reading training and testing data")

#     # Read the training and testing data with utf-8 encoding
#     train_lines = [line.split() for line in train_data.read_text(encoding='utf-8').splitlines()]
#     test_lines = [line.split() for line in test_data.read_text(encoding='utf-8').splitlines()]

#     log.info(f"Total number of training examples: {len(train_lines)}")
#     log.info(f"Total number of testing examples: {len(test_lines)}")

#     assert len(train_lines) == len(test_lines), "Train and test data should have the same number of lines."

#     # Headers for output file
#     header = ['Error Type 1 Weighted', 'Error Type 1 Unweighted',
#               'Error Type 2 Weighted', 'Error Type 2 Unweighted',
#               'Error Type 3 Weighted', 'Error Type 3 Unweighted']
#     delim = '\t'
#     out.write(delim.join(header) + '\n')

#     # Variables for errors
#     errors_weighted = defaultdict(float)
#     errors_unweighted = defaultdict(float)
#     total_weighted = defaultdict(float)
#     total_unweighted = defaultdict(float)

#     # Error Type 1 (Total Errors): the true label is a named entity, but the predicted label is not
#     log.info("Calculating Error Type 1")
#     for (true_word, true_label), (pred_word, pred_label) in zip(train_lines, test_lines):
#         total_weighted[true_label] += 1
#         total_unweighted[true_label] += 1

#         if true_label != pred_label:
#             errors_weighted[true_label] += 1
#             errors_unweighted[true_label] += 1

#     # Error Type 2: the true label is PER, but the predicted label is not PER
#     log.info("Calculating Error Type 2")
#     error_type2_weighted = 0
#     error_type2_unweighted = 0
#     total_per = 0

#     for (true_word, true_label), (pred_word, pred_label) in zip(train_lines, test_lines):
#         if true_label.startswith('B-PERS') or true_label.startswith('I-PERS'):
#             total_per += 1
#             if not pred_label.startswith('B-PERS') and not pred_label.startswith('I-PERS'):
#                 error_type2_weighted += 1
#                 error_type2_unweighted += 1

#     # Error Type 3: predicting the wrong entity type (e.g., predicting ORG instead of LOC)
#     log.info("Calculating Error Type 3")
#     error_type3_weighted = 0
#     error_type3_unweighted = 0
#     total_entity_mismatch = 0

#     for (true_word, true_label), (pred_word, pred_label) in zip(train_lines, test_lines):
#         if true_label != 'O' and pred_label != 'O' and true_label != pred_label:
#             total_entity_mismatch += 1
#             error_type3_weighted += 1
#             error_type3_unweighted += 1

#     # Calculating weighted and unweighted error rates for each error type
#     weighted_error_type1 = sum(errors_weighted.values()) / sum(total_weighted.values())
#     unweighted_error_type1 = sum(errors_unweighted.values()) / len(train_lines)

#     weighted_error_type2 = error_type2_weighted / total_per if total_per != 0 else 0
#     unweighted_error_type2 = error_type2_unweighted / total_per if total_per != 0 else 0

#     weighted_error_type3 = error_type3_weighted / total_entity_mismatch if total_entity_mismatch != 0 else 0
#     unweighted_error_type3 = error_type3_unweighted / total_entity_mismatch if total_entity_mismatch != 0 else 0

#     # Writing results to output file
#     out.write(f"{weighted_error_type1:g}\t{unweighted_error_type1:g}\t"
#               f"{weighted_error_type2:g}\t{unweighted_error_type2:g}\t"
#               f"{weighted_error_type3:g}\t{unweighted_error_type3:g}\n")

# # Function to process the train and test files
# def process(train_file, test_file, output):
#     log.info("Starting the NER error analysis process")
#     log.info(f"Processing training file: {train_file}")
#     log.info(f"Processing test file: {test_file}")

#     # File paths
#     train_data = Path(train_file)
#     test_data = Path(test_file)

#     # Output file to write results
#     with open(output, 'w') as out:
#         summary(train_data, test_data, out)

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description="NER Error Analysis")
#     parser.add_argument('train_file', type=str, help="Path to the training data file")
#     parser.add_argument('test_file', type=str, help="Path to the test data file")
#     parser.add_argument('output', type=str, help="Output file to save the summary results")
    
#     args = parser.parse_args()

#     process(args.train_file, args.test_file, args.output)
##################################################################################################


import pandas as pd

# Define a function to clean up rows with unexpected number of fields
def custom_reader(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = []
        for line in file:
            tokens = line.split()
            if len(tokens) == 2:  # Only keep rows with exactly 2 fields
                lines.append(tokens)
    return pd.DataFrame(lines, columns=['Word', 'Tag'])

# Load and clean the dataset
file_path = 'train_wojoud_new.txt' 
cleaned_data = custom_reader(file_path)

# Calculate the observed distribution of tags in the dataset
observed_distribution = cleaned_data['Tag'].value_counts(normalize=True)

# Get the number of unique tags to assume a uniform distribution
num_unique_tags = observed_distribution.size

# Uniform distribution: Each tag is expected to have equal probability
expected_frequency = 1 / num_unique_tags

# Create a DataFrame to store the observed and expected frequencies
bias_df = pd.DataFrame({
    'Observed Frequency': observed_distribution,
    'Expected Frequency': expected_frequency
})

# Calculate the difference (bias) between observed and expected frequencies
bias_df['Difference'] = bias_df['Observed Frequency'] - bias_df['Expected Frequency']

# Calculate Total Variation Distance (TVD)
tvd = 0.5 * (bias_df['Observed Frequency'] - expected_frequency).abs().sum()

# Sort the DataFrame by the difference to see which entities are most biased
bias_df_sorted = bias_df.sort_values(by='Difference', ascending=False)

# Save the sorted DataFrame to a new TSV file
output_file_path = 'bias_analysis_results.tsv'  # Specify your output file path
bias_df_sorted.to_csv(output_file_path, sep='\t', index=True)

# Display the sorted DataFrame and Total Variation Distance
print(bias_df_sorted)
print(f'Total Variation Distance: {tvd}')

# input_file = "balanced_anercorp_TRAIN.txt"
# output_file = "balanced_anercorp_TRAIN_with_empty_lines.txt"

# # Open the input file and create a new output file
# with open(input_file, 'r', encoding='utf-8') as f:
#     lines = f.readlines()

# with open(output_file, 'w', encoding='utf-8') as f:
#     for line in lines:
#         # Write the original line to the output file
#         f.write(line)

#         # Add an empty line after each sentence (assuming each sentence is separated by a blank line)
#         if line.strip():  # If the line is not empty
#             f.write("\n")  # Add an empty line to separate sentences

# print(f"Empty lines added to {output_file}.")



