# Context-Aware Analysis of Social Media

A Natural Language Processing (NLP) project for **text emotion classification** using a **Bidirectional Long Short-Term Memory (BiLSTM)** neural network. The project analyzes textual data, performs exploratory data analysis and preprocessing, and trains a deep learning model to classify text into six different emotional categories.

## 📌 Project Overview

Understanding emotions expressed in social media and textual content can provide valuable insights for applications such as sentiment monitoring, customer feedback analysis, social media analytics, and human-computer interaction.

This project develops an NLP pipeline to classify text into six emotion categories:

* 😢 **Sadness**
* 😊 **Joy**
* ❤️ **Love**
* 😠 **Anger**
* 😨 **Fear**
* 😲 **Surprise**

The classification model uses a **Bidirectional LSTM (BiLSTM)** architecture implemented with TensorFlow/Keras.

---

## 🎯 Objectives

The main objectives of this project are:

1. Explore and understand the emotion text dataset.
2. Analyze the distribution of emotion labels.
3. Perform text preprocessing and data cleaning.
4. Analyze word frequency and text characteristics.
5. Transform textual data into numerical sequences.
6. Build a BiLSTM-based text classification model.
7. Evaluate model performance using classification metrics and a confusion matrix.

---

## 🗂️ Project Structure

```text
context-aware-analysis-social-media/
│
├── emotions/
│   └── text.csv
│
├── context-aware-analysis-social-media.ipynb
│
└── README.md
```

> Make sure the dataset is placed inside the `emotions/` directory so that the notebook can access it using the expected path.

---

## 📊 Dataset

The dataset contains text samples paired with emotion labels.

The original numerical labels are mapped into six emotion categories:

| Label | Emotion  |
| ----: | -------- |
|     0 | Sadness  |
|     1 | Joy      |
|     2 | Love     |
|     3 | Anger    |
|     4 | Fear     |
|     5 | Surprise |

The notebook initially loads the dataset using:

```python
df = pd.read_csv('emotions/text.csv')
```

---

## 🔍 Exploratory Data Analysis

The project performs several exploratory analyses before model training.

### Dataset Inspection

The dataset is inspected for:

* Dataset dimensions
* Missing values
* Label distribution
* Text length statistics

An unnecessary `Unnamed: 0` column is removed during preprocessing.

### Emotion Distribution

The distribution of emotion labels is visualized using a count plot to identify the number of samples available for each emotion category.

### Text Length Analysis

The project calculates the length of each text sample and analyzes its distribution using:

* Histogram
* Box plot
* Descriptive statistics

Z-score filtering is also applied to remove text-length outliers.

---

## 🧹 Text Preprocessing

Several preprocessing steps are applied to the text data.

### 1. Stopword Removal

English stopwords are removed using NLTK:

```python
stop_words = stopwords.words('english')
```

### 2. Word Frequency Analysis

The project analyzes frequently occurring words using Python's `Counter`.

The most common words are visualized to better understand the vocabulary distribution.

### 3. Common Word Removal

Highly frequent words are removed from the dataset to reduce noise.

### 4. Rare Word Removal

Words occurring three times or fewer are also removed to reduce vocabulary sparsity.

### 5. Emotion Word Clouds

Word clouds are generated for each emotion category to visualize frequently occurring words associated with:

* Sadness
* Joy
* Love
* Anger
* Fear
* Surprise

---

## 🔢 Text Tokenization

The cleaned text is converted into numerical sequences using the Keras `Tokenizer`.

The tokenizer configuration includes:

```python
vocab_size = 10000
tokenizer = Tokenizer(
    num_words=vocab_size,
    oov_token='<oov>'
)
```

Each text sample is converted into a sequence of integer token IDs.

The sequence length is then determined based on the mean and standard deviation of the dataset's sequence lengths:

```python
max_seq_len = int(np.mean(seq_len_list) + np.std(seq_len_list))
```

Sequences are padded using:

```python
pad_sequences(
    sequences,
    truncating='post',
    padding='pre',
    maxlen=max_seq_len
)
```

---

## 🧪 Train, Validation, and Test Data

The dataset is divided into training and test data.

Approximately **80% of the dataset** is initially selected as training data, while the remaining data is used as the test set.

The training data is subsequently split into:

* **Training set:** 80%
* **Validation set:** 20%

The labels are converted into categorical representations using:

```python
to_categorical()
```

---

## 🧠 Model Architecture

The project uses a **Bidirectional LSTM** architecture.

The model consists of:

```text
Input
  │
  ▼
Embedding
  │
  ▼
Batch Normalization
  │
  ▼
Bidirectional LSTM (64 units)
  │
  ▼
Bidirectional LSTM (32 units)
  │
  ▼
Dense (16 units, ReLU)
  │
  ▼
Dense (6 units, Softmax)
```

### Model Implementation

```python
lstm_model = Sequential([
    Input(shape=(max_seq_len,)),
    Embedding(len(word_idx) + 1, 64),
    BatchNormalization(),
    Bidirectional(
        LSTM(64, return_sequences=True, dropout=0.4)
    ),
    Bidirectional(
        LSTM(32)
    ),
    Dense(16, activation='relu'),
    Dense(6, activation='softmax')
])
```

### Training Configuration

The model is compiled using:

* **Loss:** Categorical Crossentropy
* **Optimizer:** Adam
* **Metric:** Accuracy
* **Epochs:** 10
* **Batch Size:** 48

```python
lstm_model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
```

---

## 📈 Model Evaluation

The trained model is evaluated using the test dataset.

### Classification Report

The project generates a classification report containing standard classification metrics for each emotion class.

The evaluation includes:

* Precision
* Recall
* F1-score
* Support

```python
classification_report(
    test_labels,
    predicted_labels.round()
)
```

### Confusion Matrix

A confusion matrix is also generated to analyze how well the model distinguishes between the six emotion categories.

The matrix provides insight into:

* Correct predictions for each emotion
* Misclassification between emotions
* Class-specific prediction performance

---

## 🛠️ Technologies & Libraries

### Programming Language

* Python

### Data Processing

* NumPy
* Pandas

### Data Visualization

* Matplotlib
* Seaborn
* WordCloud

### Natural Language Processing

* NLTK

### Machine Learning

* Scikit-learn
* SciPy

### Deep Learning

* TensorFlow
* Keras

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/context-aware-analysis-social-media.git
cd context-aware-analysis-social-media
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scipy nltk wordcloud scikit-learn tensorflow
```

### 3. Prepare the dataset

Place the dataset in:

```text
emotions/text.csv
```

### 4. Run the notebook

Open:

```text
context-aware-analysis-social-media.ipynb
```

using Jupyter Notebook, JupyterLab, or Google Colab.

Run the cells sequentially from data loading and exploratory analysis through model evaluation.

---

## 💡 Key Takeaways

This project demonstrates an end-to-end NLP workflow:

```text
Raw Text
   ↓
Data Exploration
   ↓
Data Cleaning
   ↓
Stopword Removal
   ↓
Word Frequency Analysis
   ↓
Rare/Common Word Filtering
   ↓
Tokenization
   ↓
Sequence Padding
   ↓
Train / Validation / Test Split
   ↓
BiLSTM Model
   ↓
Model Training
   ↓
Classification Report
   ↓
Confusion Matrix
```

The project highlights the application of **deep learning for multi-class emotion classification** and demonstrates how sequential neural networks such as LSTM can be applied to textual data.

---

## 🔮 Future Improvements

Potential improvements for future development include:

* Implementing stratified train-validation-test splitting.
* Adding early stopping and model checkpointing.
* Experimenting with different LSTM architectures and hyperparameters.
* Comparing BiLSTM with GRU, CNN, and Transformer-based architectures.
* Using pretrained word embeddings such as Word2Vec, GloVe, or FastText.
* Experimenting with modern Transformer models such as BERT.
* Adding precision, recall, and F1-score visualizations.
* Deploying the trained model as an interactive web application.

---

## 👨‍💻 Author

**Yanuar Putra Kharisma Adhiyasa**

Informatics Engineering
Faculty of Computer Science
Universitas Brawijaya

### Areas of Interest

* Machine Learning
* Natural Language Processing
* Deep Learning
* Data Analysis
* Artificial Intelligence

---

## 📄 License

This project is intended for educational and portfolio purposes.
