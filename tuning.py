import pandas as pd
import re
import nltk
import joblib
import time
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# DOWNLOAD NLTK DATA
# ==================================================

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ==================================================
# 1. CREATE SENTIMENT DATASET
# ==================================================

positive_reviews = [
    "This product is amazing and works perfectly",
    "I really love this product",
    "The quality is excellent",
    "This is the best product I have used",
    "I am very happy with my purchase",
    "The service was fast and helpful",
    "The product exceeded my expectations",
    "Everything was perfect and enjoyable",
    "I highly recommend this product",
    "The experience was wonderful",
    "The product is reliable and useful",
    "I am satisfied with the quality",
    "The delivery was quick and smooth",
    "This item is worth the money",
    "The customer service was excellent",
    "I had a great experience",
    "The design is beautiful and attractive",
    "This product is easy to use",
    "The performance is impressive",
    "I will definitely buy this again"
]

negative_reviews = [
    "This product is terrible and does not work",
    "I really hate this product",
    "The quality is very poor",
    "This is the worst product I have used",
    "I am disappointed with my purchase",
    "The service was slow and unhelpful",
    "The product did not meet my expectations",
    "Everything was frustrating and disappointing",
    "I do not recommend this product",
    "The experience was horrible",
    "The product is unreliable and useless",
    "I am unhappy with the quality",
    "The delivery was very late",
    "This item is not worth the money",
    "The customer service was terrible",
    "I had a very bad experience",
    "The design is unattractive",
    "This product is difficult to use",
    "The performance is disappointing",
    "I will never buy this again"
]

texts = []
labels = []

# Create 100 positive samples
for i in range(100):
    review = positive_reviews[
        i % len(positive_reviews)
    ]

    texts.append(
        f"{review}. Positive review {i + 1}"
    )

    labels.append("Positive")

# Create 100 negative samples
for i in range(100):
    review = negative_reviews[
        i % len(negative_reviews)
    ]

    texts.append(
        f"{review}. Negative review {i + 1}"
    )

    labels.append("Negative")

data = pd.DataFrame({
    "text": texts,
    "label": labels
})

# Save dataset
data.to_csv(
    "dataset.csv",
    index=False
)

print("Dataset created successfully!")
print("Total samples:", len(data))

# ==================================================
# 2. TEXT PREPROCESSING
# ==================================================

stop_words = set(
    stopwords.words("english")
)

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(
        r"[^a-z\s]",
        "",
        text
    )

    # Tokenization
    words = text.split()

    cleaned_words = []

    for word in words:

        # Remove stopwords
        if word not in stop_words:

            # Lemmatization
            word = lemmatizer.lemmatize(
                word
            )

            cleaned_words.append(
                word
            )

    return " ".join(
        cleaned_words
    )


# Apply preprocessing
data["cleaned_text"] = (
    data["text"]
    .apply(preprocess_text)
)

print(
    "Text preprocessing completed!"
)

# ==================================================
# 3. TRAIN-TEST SPLIT
# ==================================================

X = data["cleaned_text"]

y = data["label"]

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

# ==================================================
# 4. BASELINE MODEL
# ==================================================

baseline_pipeline = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000
        )
    ),

    (
        "model",
        LogisticRegression(
            max_iter=1000
        )
    )

])

print(
    "\nTraining baseline model..."
)

baseline_start = time.time()

baseline_pipeline.fit(
    X_train,
    y_train
)

baseline_time = (
    time.time()
    - baseline_start
)

baseline_predictions = (
    baseline_pipeline.predict(
        X_test
    )
)

baseline_accuracy = (
    accuracy_score(
        y_test,
        baseline_predictions
    )
)

print(
    f"Baseline Accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

# ==================================================
# 5. GRID SEARCH CV
# ==================================================

param_grid = {

    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "tfidf__max_features": [
        1000,
        3000
    ],

    "model__C": [
        0.1,
        1,
        10
    ],

    "model__solver": [
        "liblinear",
        "lbfgs"
    ]

}

grid_search = GridSearchCV(

    estimator=Pipeline([

        (
            "tfidf",
            TfidfVectorizer()
        ),

        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )

    ]),

    param_grid=param_grid,

    cv=3,

    scoring="accuracy",

    n_jobs=-1

)

print(
    "\nRunning GridSearchCV..."
)

grid_start = time.time()

grid_search.fit(
    X_train,
    y_train
)

grid_time = (
    time.time()
    - grid_start
)

grid_model = (
    grid_search.best_estimator_
)

grid_predictions = (
    grid_model.predict(
        X_test
    )
)

grid_accuracy = (
    accuracy_score(
        y_test,
        grid_predictions
    )
)

print(
    "\nGridSearchCV Results"
)

print(
    "Best Parameters:",
    grid_search.best_params_
)

print(
    f"Best CV Score: "
    f"{grid_search.best_score_ * 100:.2f}%"
)

print(
    f"Test Accuracy: "
    f"{grid_accuracy * 100:.2f}%"
)

# ==================================================
# 6. RANDOMIZED SEARCH CV
# ==================================================

param_distribution = {

    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "tfidf__max_features": [
        1000,
        2000,
        3000,
        5000
    ],

    "model__C": [
        0.01,
        0.1,
        1,
        10,
        100
    ],

    "model__solver": [
        "liblinear",
        "lbfgs"
    ]

}

random_search = RandomizedSearchCV(

    estimator=Pipeline([

        (
            "tfidf",
            TfidfVectorizer()
        ),

        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )

    ]),

    param_distributions=(
        param_distribution
    ),

    n_iter=10,

    cv=3,

    scoring="accuracy",

    random_state=42,

    n_jobs=-1

)

print(
    "\nRunning RandomizedSearchCV..."
)

random_start = time.time()

random_search.fit(
    X_train,
    y_train
)

random_time = (
    time.time()
    - random_start
)

random_model = (
    random_search.best_estimator_
)

random_predictions = (
    random_model.predict(
        X_test
    )
)

random_accuracy = (
    accuracy_score(
        y_test,
        random_predictions
    )
)

print(
    "\nRandomizedSearchCV Results"
)

print(
    "Best Parameters:",
    random_search.best_params_
)

print(
    f"Best CV Score: "
    f"{random_search.best_score_ * 100:.2f}%"
)

print(
    f"Test Accuracy: "
    f"{random_accuracy * 100:.2f}%"
)

# ==================================================
# 7. PERFORMANCE COMPARISON
# ==================================================

results = pd.DataFrame({

    "Model": [

        "Before Tuning",

        "GridSearchCV",

        "RandomizedSearchCV"

    ],

    "Accuracy": [

        round(
            baseline_accuracy * 100,
            2
        ),

        round(
            grid_accuracy * 100,
            2
        ),

        round(
            random_accuracy * 100,
            2
        )

    ],

    "Training Time (Seconds)": [

        round(
            baseline_time,
            2
        ),

        round(
            grid_time,
            2
        ),

        round(
            random_time,
            2
        )

    ]

})

print(
    "\nPERFORMANCE COMPARISON"
)

print(
    results.to_string(
        index=False
    )
)

results.to_csv(

    "comparison_results.csv",

    index=False

)

# ==================================================
# 8. ACCURACY COMPARISON GRAPH
# ==================================================

plt.figure(
    figsize=(9, 5)
)

plt.bar(

    results["Model"],

    results["Accuracy"]

)

plt.title(
    "Accuracy Before and After Tuning"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.ylim(
    0,
    100
)

plt.tight_layout()

plt.savefig(
    "accuracy_comparison.png"
)

plt.show()

# ==================================================
# 9. SAVE BEST MODEL
# ==================================================

best_model = grid_model

best_model_name = (
    "GridSearchCV Tuned "
    "Logistic Regression"
)

if random_accuracy > grid_accuracy:

    best_model = random_model

    best_model_name = (
        "RandomizedSearchCV Tuned "
        "Logistic Regression"
    )

joblib.dump(

    best_model,

    "best_model.pkl"

)

print(
    f"\nBest Model: "
    f"{best_model_name}"
)

print(
    "Best model saved successfully!"
)

# ==================================================
# 10. CONFUSION MATRIX
# ==================================================

best_predictions = (
    best_model.predict(
        X_test
    )
)

matrix = confusion_matrix(

    y_test,

    best_predictions,

    labels=[
        "Negative",
        "Positive"
    ]

)

display = ConfusionMatrixDisplay(

    confusion_matrix=matrix,

    display_labels=[
        "Negative",
        "Positive"
    ]

)

display.plot()

plt.title(
    "Confusion Matrix - Tuned Model"
)

plt.savefig(
    "confusion_matrix.png"
)

plt.show()

# ==================================================
# 11. USER INPUT PREDICTION
# ==================================================

print(
    "\n" + "=" * 50
)

print(
    "TUNED SENTIMENT "
    "PREDICTION SYSTEM"
)

print(
    "=" * 50
)

user_text = input(
    "\nEnter text: "
)

cleaned_input = (
    preprocess_text(
        user_text
    )
)

prediction = (
    best_model.predict(
        [cleaned_input]
    )[0]
)

print(
    "\nPrediction "
    "(Tuned Model):",
    prediction
)