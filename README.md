
# SpamGuard AI

SpamGuard AI is a machine learning-based spam message detection system developed as part of InternPe Tasks 5 and 6.

The application analyzes email or SMS text and classifies it as either **Spam** or **Legitimate** using Natural Language Processing and machine learning.

## Live Demo

🌐 **Streamlit App:**  
https://spamguard-ai-e9qmfvranmpd6fyuq9ngif.streamlit.app/

## GitHub Repository

🔗 https://github.com/suryateja69/SpamGuard-AI

## Project Results

- Best Model: Multinomial Naive Bayes
- Accuracy: 98.84%
- Precision: 100.00%
- Recall: 90.84%
- F1 Score: 95.20%
- Total Messages: 5,169

## Features

- Spam and legitimate message classification
- Text preprocessing and cleaning
- TF-IDF feature extraction
- Multiple machine learning model comparison
- Confidence score and spam probability
- Interactive Streamlit web application
- Responsive user interface
- Model performance visualizations

## Machine Learning Models Compared

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

Multinomial Naive Bayes produced the best overall performance and was selected for deployment.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- TF-IDF Vectorization
- Streamlit
- Google Colab

## Project Workflow

1. Downloaded the SMS Spam Collection dataset.
2. Removed duplicate and missing records.
3. Cleaned URLs, email addresses, currency symbols and numbers.
4. Converted labels into numerical values.
5. Split the dataset into training and testing sets.
6. Converted message text into TF-IDF features.
7. Trained and compared multiple classification models.
8. Selected the best-performing model.
9. Saved the model and vectorizer using Pickle.
10. Built an interactive Streamlit application.

## Project Structure

```text
SpamGuard-AI/
│
├── app.py
├── README.md
├── requirements.txt
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── model_metadata.pkl
├── model_comparison_results.csv
├── spamguard_cleaned_dataset.csv
│
└── spamguard_visualizations/
    ├── class_distribution.png
    ├── message_length_distribution.png
    ├── model_comparison.png
    └── confusion_matrix.png
