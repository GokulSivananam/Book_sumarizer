# Book Summary AI

A simple Book Summary AI application built with Python and Streamlit that helps users find relevant book summaries based on their input.

## Features

- **Text Similarity Search**: Uses TF-IDF vectorization and cosine similarity to find relevant books
- **Interactive Interface**: Clean Streamlit web interface
- **Category Filtering**: Shows books from different categories (science, biography, politics, economics, etc.)
- **Relevance Scoring**: Displays similarity scores for each recommendation

## How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run book_summary_ai.py
```

3. Open your browser and go to the displayed URL (usually http://localhost:8501)

## How to Use

1. Enter a topic or describe what you're looking for in the text area
2. Click "Find Books" to get recommendations
3. Browse through the recommended books and their summaries
4. Check the sidebar for dataset statistics

## Algorithm

The application uses a simple but effective text similarity algorithm:
- **TF-IDF Vectorization**: Converts text to numerical vectors
- **Cosine Similarity**: Measures similarity between user input and book content
- **Top-K Selection**: Returns the most relevant books based on similarity scores

## Dataset

The application uses a CSV file containing:
- Book names
- Book summaries
- Categories (science, biography, politics, economics, relationships, environment)