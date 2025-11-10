import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load the dataset
@st.cache_data
def load_data():
    return pd.read_csv('books_summary.csv')

def find_similar_books(user_input, df, top_k=3):
    # Clean data and combine book names and summaries
    df_clean = df.dropna(subset=['book_name', 'summaries'])
    book_texts = (df_clean['book_name'].fillna('') + ' ' + df_clean['summaries'].fillna('')).tolist()
    
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(book_texts)
    
    # Transform user input
    user_vector = vectorizer.transform([user_input])
    
    # Calculate cosine similarity
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    # Get top k similar books
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        if similarities[idx] > 0:  # Only include books with some similarity
            results.append({
                'book_name': df_clean.iloc[idx]['book_name'],
                'summary': df_clean.iloc[idx]['summaries'],
                'category': df_clean.iloc[idx]['categories'],
                'similarity': similarities[idx]
            })
    
    return results

def main():
    st.title("📚 Book Summary AI")
    st.write("Enter a topic or describe what you're looking for, and I'll find relevant book summaries!")
    
    # Load data
    df = load_data()
    
    # User input
    user_input = st.text_area("What kind of book are you looking for?", 
                             placeholder="e.g., productivity, relationships, science, business...")
    
    if st.button("Find Books"):
        if user_input:
            with st.spinner("Searching for relevant books..."):
                results = find_similar_books(user_input, df)
                
                if results:
                    st.success(f"Found {len(results)} relevant books:")
                    
                    for i, book in enumerate(results, 1):
                        with st.expander(f"{i}. {book['book_name']} (Category: {book['category']})"):
                            st.write("**Summary:**")
                            st.write(book['summary'])
                            st.write(f"**Relevance Score:** {book['similarity']:.2f}")
                else:
                    st.warning("No relevant books found. Try different keywords!")
        else:
            st.error("Please enter your search query!")

    # Show some statistics
    st.sidebar.header("Dataset Info")
    st.sidebar.write(f"Total books: {len(df)}")
    st.sidebar.write(f"Categories: {df['categories'].nunique()}")
    
    # Show category distribution
    category_counts = df['categories'].value_counts()
    st.sidebar.write("**Top Categories:**")
    for cat, count in category_counts.head().items():
        st.sidebar.write(f"- {cat}: {count}")

if __name__ == "__main__":
    main()