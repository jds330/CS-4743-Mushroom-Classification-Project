# CS 4347 Project: Mushroom Classification
# Author: Jason Strouphauer
# NetID: jds330

#main.py: Takes mushrooms_clean.csv. encodes, tunes, train, and evaluates
# Logistic Regresstion, Naive Bayes, MLP neural network..

# Documentation and References: https://scikit-learn.org/stable/modules/naive_bayes.html for Naive Bayes
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html for Logistic Regression
# Class Jupyter Notebook Assignmnts 
# Claude AI used for assitance in one-hot encoding,formatting plots, general bugfixing and organization. AI sections labeled in code


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from tensorflow import keras
from sklearn.model_selection import GridSearchCV #for validation - Assignment 7

#For plots
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

#Ref Assigmnent 3 Titanic Logistic regression
SEED =4347
training_data = pd.read_csv("mushrooms_clean.csv")


#Format header
def header(title):
    print("\n" +" "* 80)
    print(title)
    print("=" *80)

# Evaluate Models - Metrics Accuracy, Precision, Recall, F1, Confusion matrix
def evaluate_model(model, y_true, y_pred):
    #Unpack in Sklearn order - TN,FP,FN,TP
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    #Assignment 1 - use numpy?
    return{
        "model:":model,
        "accuracy:": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall:": recall_score(y_true, y_pred),
        "f1:": f1_score(y_true, y_pred),
        "false_positives:": fp,
        "false_negatives:": fn
    }

#1.) Encoding -------------------------------------------------------------------------------------
header("Encode")
print("Encoding Complete")
#map possible classes edible or poisonous
mush_class = {
    "e":0,
    "p":1
}
training_data["class"] = training_data["class"].map(mush_class)

#Assignment 3 - Map to integers
#Map attributes - AI help
for col in training_data.columns:
    if col == "class":
        continue
    attribute = sorted(training_data[col].unique())
    a_map= {attribute:number for number, attribute in enumerate(attribute)}
    training_data[col] = training_data[col].map(a_map)
#print(training_data.head()) #check if this worked



#2.) Split  ---------------------------------------------------------------------------------------
#flatten DO NOT NEED, ALREADY 1D
#yArray = np.ravel(y)
header("Split")
print("80/20 Stratified Split Complete")
X = training_data.drop(columns="class") # drop labels, keep attributs
y = training_data["class"] #kep labels
#Split and randomize split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)


#3.) INITIALIZE MODELS AND FIT - LOGISTIC REGRESSION, NAIVE BAYES - ADD NEURAL NETWORK----------------
#NAIVE BAYES - Tune alpha with 6-fold verification and keep best
#bayesModel = CategoricalNB(min_categories=X.nunique().values)
#Add verification step - Assignment 7 k folds
header("Naive Bayes")
cv = StratifiedKFold(n_splits=6, shuffle=True, random_state=SEED) #6 splits, always shuffle
nb_grid= GridSearchCV(CategoricalNB(min_categories=X.nunique().values),
                      param_grid={"alpha":[0.001,0.01,0.1,0.5,1,10]},
                      cv =cv, scoring="recall"
                      )
nb_grid.fit(X_train, y_train)
print("NB best:", nb_grid.best_params_, "validation recall:", round(nb_grid.best_score_, 4))#remove
bayesModel = nb_grid.best_estimator_
nb_pred=bayesModel.predict(X_test)
print("NB accuracy:",accuracy_score(y_test, nb_pred))

#Code from https://scikit-learn.org/stable/modules/naive_bayes.html
print("Number of mislabeled points out of a total %d points : %d"
      % (X_test.shape[0], (y_test != nb_pred).sum()))


#Logistic Regression - https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
#AI help - OneHotencoding
X_train_ohe = pd.get_dummies(X_train.astype(str))
X_test_ohe = pd.get_dummies(X_test.astype(str)).reindex(columns=X_train_ohe.columns, fill_value=0)
#end
header("Logistic Regression")
lr_grid= GridSearchCV(LogisticRegression(max_iter=1000,random_state=SEED),
                      param_grid={"C":[0.001,0.01,0.1,0.5,1,10]},
                      cv =cv, scoring="recall"
                      )
lr_grid.fit(X_train_ohe, y_train)
print("LR best C:", lr_grid.best_params_, "validation recall", round(lr_grid.best_score_, 4))
logisticModel= lr_grid.best_estimator_
lr_pred=logisticModel.predict(X_test_ohe)

#Neural Network
#Assignment 4 -  Binary classification - Outer layer = Dense(1, activation="sigmoid")
#Loss = Binary crossentropy
#Priction rule= Label 1 if prob >.49
header("MLP")
keras.utils.set_random_seed(SEED)
X_mush_train= X_train_ohe.astype("float32")
X_mush_test = X_test_ohe.astype("float32")

NN_Model = keras.Sequential([
    keras.Input(shape=(X_mush_train.shape[1],)),
    keras.layers.Dense(12, activation='relu'), 
    keras.layers.Dense(1, activation='sigmoid'),
])
NN_Model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                 loss="binary_crossentropy",
                 metrics=["accuracy"])

history=NN_Model.fit(X_mush_train, y_train, validation_split=0.2, epochs=10, batch_size=64, verbose=2)


#AI plot
#4.)Plot training vs validation loss and accuracy- Assignment 4---------------------------------------
epochs = range(1, len(history.history["loss"]) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

#loss
ax1.plot(epochs, history.history["loss"], marker="o", color="gray", label="Training")
ax1.plot(epochs, history.history["val_loss"], marker="o", color="tab:blue", label="Validation")
ax1.set(title="Neural Network: loss per epoch", xlabel="Epoch", ylabel="Binary cross-entropy loss")
ax1.set_xticks(list(epochs))
ax1.grid(alpha=0.3)
ax1.legend()

#accuracy
ax2.plot(epochs, history.history["accuracy"], marker="o", color="gray", label="Training")
ax2.plot(epochs, history.history["val_accuracy"], marker="o", color="tab:blue", label="Validation")
ax2.set(title="Neural Network: accuracy per epoch", xlabel="Epoch", ylabel="Accuracy")
ax2.set_xticks(list(epochs))
ax2.grid(alpha=0.3)
ax2.legend()

plt.savefig("nn_learning_curves.png", dpi=200)  #saves an image for the report/slides
plt.show()
#end

NN_Model.summary()
NN_Model_pred = (NN_Model.predict(X_mush_test, verbose=0).ravel()>=0.5).astype(int)
print("NN acuracy:", accuracy_score(y_test,NN_Model_pred))


#5..) Evaluate ------------------------------------------------------------------------------------
header("Final Results")
results=pd.DataFrame([
    evaluate_model("Naive Bayes", y_test, nb_pred),
    evaluate_model("Logistic Regression", y_test, lr_pred),
    evaluate_model("Neural Network", y_test, NN_Model_pred)
    ])

print(results.round(4).to_string())

#display for jupyter only
#display(nb_results.round(4))
#display(lr_results.round(4))

#PLOT THE RESULTS (Confusion Matrix)- Assigment 1 point 5
fig, axes = plt.subplots(1,3, figsize=(14,4), layout="constrained")

ConfusionMatrixDisplay.from_predictions(
    y_test, nb_pred, display_labels=["edible", "poisonous"],
    cmap="Blues", colorbar=False, ax=axes[0]
)
axes[0].set_title("Naive Bayes")

ConfusionMatrixDisplay.from_predictions(
    y_test, lr_pred, display_labels=["edible", "poisonous"],
    cmap="Blues", colorbar=False, ax=axes[1]
)
axes[1].set_title("Logistic Regression")

ConfusionMatrixDisplay.from_predictions(
    y_test, NN_Model_pred, display_labels=["edible", "poisonous"],
    cmap="Blues", colorbar=False, ax=axes[2]
)
axes[2].set_title("Neural Network")
plt.show()

