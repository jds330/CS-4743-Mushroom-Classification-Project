# CS-4743-Mushroom-Classification-Project
CS 4347 Mushroom Classification Project
Author: Jason Strouphauer

This projects implements and compares three machine learning models: Naive Bayes, Logistic Regression, and MLP Neural Network. 

# Results
<img width="479" height="94" alt="Screenshot 2026-12-04 at 7 55 54 PM" src="https://github.com/user-attachments/assets/9135d69f-ee3d-41b9-85e7-1cb507494100" />

Logistic Regression was found to be the best performing model due to its flawless predictions and simple implementation


# Dataset
From the UCI Machine Learning Repository. 8,124 samples with 22 categorial attributes. Labels are (e) for edible and (p) for poisonous. Dataset is free for public use: https://archive.ics.uci.edu/dataset/73/mushroom

# Files
clean.py: Loads, cleans, and summarizes raw and cleaned datasets. Saves mushrooms_clean.csv
main.py: Encodes, splits, tunes, trains, and evaluates each model. Plots learning curves and confusion matrix.

# Setup
Dependencies:
pandas 
numpy 
scikit-learn 
matplotlib 
tensorflow 
ipython

Install with pip install -r requirements.txt

Run files in sequential order. Make sure you have the raw mushrooms.csv dataset in the same directory:
python clean.py
python main.py

