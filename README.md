# CS-4743-Mushroom-Classification-Project
CS 4347 Mushroom Classification Project
Author: Jason Strouphauer

This projects implements and compares three machine learning models: Naive Bayes, Logistic Regression, and MLP Neural Network. 

# Dataset
From the UCI Machine Learning Repository. 8,124 samples with 22 categorial attributes. Labels are (e) for edible and (p) for poisonous. https://archive.ics.uci.edu/dataset/73/mushroom

# Files
clean.py: Loads, cleans, and summarizes raw and cleaned datasets. Saves mushrooms_clean.csv
main.py: Encodes, splits, tunes, trains, and evaluates each model. Plots learning curves and confusion matrix.

# Setup
Dependencies:
pip install pandas 
pip install numpy 
pip install scikit-learn 
pip install matplotlib 
pip install tensorflow 
pip install ipython

Run files in sequential order. Make sure you have the raw mushrooms.csv dataset in the same directory:
python clean.py
python main.py

