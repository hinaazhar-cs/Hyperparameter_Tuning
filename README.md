Hyperparameter Tuning Project

This project is about improving the performance of a sentiment analysis model using hyperparameter tuning.

I used Logistic Regression as the main model. First, I trained a basic model and checked its accuracy. After that, I used GridSearchCV and RandomizedSearchCV to find better parameter values.

The dataset contains positive and negative reviews. The text was converted to lowercase, punctuation was removed, stopwords were removed, and lemmatization was applied. TF-IDF was used to convert the text into numerical features.

The project compares:

Before Tuning
GridSearchCV
RandomizedSearchCV

The results include accuracy and training time. The best model is saved using Joblib. The program also allows the user to enter a sentence and get a Positive or Negative prediction.

Files:

dataset.csv
tuning.py
best_model.pkl
comparison_results.csv
accuracy_comparison.png
confusion_matrix.png

How to run:

Install the required libraries:

pip install pandas scikit-learn nltk matplotlib joblib

Run the project:

python tuning.py