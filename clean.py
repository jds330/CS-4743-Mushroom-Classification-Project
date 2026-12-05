# CS 4347 Project: Mushroom Classification
# Author: Jason Strouphauer
# NetID: jds330

#clean.py: Load mushrooms.csv, examine, clean, Output mushrooms_clean.csv

import pandas as pd
import numpy as np
from IPython.display import display

#Set seed and load dataset
SEED=4347
rng = np.random.default_rng(SEED)
DATA_PATH = "mushrooms.csv"
mushrooms = pd.read_csv(DATA_PATH)

#Format header
def header(title):
    print("\n" +" "* 80)
    print(title)
    print("=" *80)

header("Print Shape")
print("shape:", mushrooms.shape)
print("number of attributes:", mushrooms.shape[1] - 1)
display(mushrooms.head())
mushrooms.info()

class_counts = mushrooms["class"].value_counts()
print(class_counts)
print((class_counts/ len(mushrooms)).round(3))

#missing values are stored as "?" - count  per column
header("Unknowns")
question_marks = (mushrooms == "?").sum()
print("columns with '?' values:")
print(question_marks[question_marks > 0])

#unique categories per column
header("Unique Attributes per Column")
print(mushrooms.nunique().sort_values())

#Return cleaned dataframe
def clean_mushroom_data(raw_df):
    clean_df = raw_df.copy()
    clean_df = raw_df.replace("?", "unknown") #replace ?
    constant_cols = [col for col in clean_df.columns if clean_df[col].nunique()==1] #Future test? remove 2 unique columns)
    return clean_df.drop(columns=constant_cols)

#Complete clean and save cleaned csv
CLEAN_DATASET = clean_mushroom_data(mushrooms)
print("Cleaned Shape: ", CLEAN_DATASET.shape)
CLEAN_DATASET.to_csv("mushrooms_clean.csv",index=False)