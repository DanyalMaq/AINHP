import os
import pandas as pd
import random
import json

# Define your base path for the videos
target_dir = "test"
base_path = f"{target_dir}_reframe"

# List of possible questions and answers
questions = [
    "Is there mutual ventral contact in this video?",
    "Does this video show mutual ventral contact?",
    "Can you tell if mutual ventral contact occurs in this video?",
    "Is mutual ventral contact visible in the footage?",
    "Does the video include mutual ventral contact?",
    "Is there any mutual ventral contact happening in this video?",
    "Is mutual ventral contact present in this video clip?",
    "Are the subjects in this video in mutual ventral contact?",
    "Does the video display mutual ventral contact between the subjects?",
    "Is there any evidence of mutual ventral contact in this video?",
    "Are the individuals in this video engaged in mutual ventral contact?",
    "Can you identify mutual ventral contact in this footage?",
    "Is mutual ventral contact occurring between the subjects in the video?",
    "Do the individuals in this video maintain mutual ventral contact?",
    "Are the bodies of the subjects in mutual ventral contact in this video?"
]

yes_answers = [
    "Yes, mutual ventral contact is present.",
    "Yes, the video shows mutual ventral contact.",
    "Yes, the subjects are in mutual ventral contact.",
    "Yes, mutual ventral contact is occurring in the video.",
    "Yes, the video contains mutual ventral contact.",
    "Yes, the individuals are in mutual ventral contact.",
    "Yes, there is mutual ventral contact shown in the footage.",
    "Yes, the bodies are in mutual ventral contact in this video."
]

no_answers = [
    "No, mutual ventral contact is not present.",
    "No, there is no mutual ventral contact visible.",
    "No, the video does not feature mutual ventral contact.",
    "No, I don’t see any mutual ventral contact.",
    "No, mutual ventral contact is absent from this video.",
    "No, there is no evidence of mutual ventral contact.",
    "No, mutual ventral contact does not occur in this video."
]

# Function to generate the conversation structure for each video
def generate_conversation(video_file, label):
    video_path = os.path.join(base_path, video_file)
    
    # Randomly select a question and corresponding answer based on the label
    question = random.choice(questions)
    answer = random.choice(yes_answers) if label == 0 else random.choice(no_answers)
    
    # Construct the conversation structure
    conversation = {
        "messages": [
            {
                "role": "user",
                "content": f"<video>{question}"
            },
            {
                "role": "assistant",
                "content": answer
            }
        ],
        "videos": [video_path]
    }
    
    return conversation

# Read the CSV file
test_df = pd.read_csv(f"monkey_data_processed/{target_dir}_reframe.csv")

# Initialize the list to store all conversation objects
conversations_list = []

# Iterate through the DataFrame and generate conversations for each video
for i, (_, row) in enumerate(test_df.iterrows()):
    # if i < 80:
    #     continue
    # if i == 128:
    #     break
    video_file = row['file_path']
    label = row['label_name']
    
    # Generate conversation and append it to the list
    conversation = generate_conversation(video_file, label)
    conversations_list.append(conversation)

# Save the output to a JSON file
with open(f"monkey_data_processed/{target_dir}_qwen.json", "w") as json_file:
    json.dump(conversations_list, json_file, indent=2)

print("JSON file has been saved as output.json.")
