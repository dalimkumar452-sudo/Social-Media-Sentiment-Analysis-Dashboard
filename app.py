import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import sys
import os

# Set page configuration
st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide", page_icon="📊")

# 1. Path setup & Data processing logic
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
try:
    from preprocess import clean_text
except ImportError:
    st.error("Could not find preprocess.py in the src folder!")

# Caching for performance
@st.cache_data
def get_bulk_predictions(_model, _vectorizer, dataframe):
    dataframe['clean_text'] = dataframe['text'].apply(clean_text)
    vec_data = _vectorizer.transform(dataframe['clean_text'])
    dataframe['Sentiment'] = _model.predict(vec_data)
    return dataframe

# Load Models
@st.cache_resource
def load_models():
    model = joblib.load('models/sentiment_model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')
    return model, vectorizer

try:
    model, vectorizer = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}. Please run 'python src/train_model.py' first.")

# Header Section
st.title("📊 Social Media Sentiment Analysis Dashboard")
st.markdown("Analyze brand reputation using Machine Learning.")

# Single Comment Analysis
st.divider()
st.subheader("🔍 Real-time Sentiment Analysis")
user_input = st.text_input("Analyze a single post:", placeholder="Type something like 'This is great!'")

if st.button("Predict Sentiment"):
    if user_input:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        if prediction == 'Positive':
            st.success(f"Result: {prediction} 😊")
        elif prediction == 'Negative':
            st.error(f"Result: {prediction} 😡")
        else:
            st.warning(f"Result: {prediction} 😐")
    else:
        st.warning("Please enter text first.")

# Bulk CSV Simulation
st.divider()
st.subheader("📁 Bulk Data Simulation (Upload CSV)")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        # Load data
        try:
            df = pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(uploaded_file, encoding='latin1')

        if 'text' in df.columns:
            with st.spinner('Analyzing...'):
                processed_df = get_bulk_predictions(model, vectorizer, df)
            
            col1, col2 = st.columns([1, 1])
            with col1:
                st.write("### 📝 Analysis Results")
                st.dataframe(processed_df[['text', 'Sentiment']], use_container_width=True)
            with col2:
                st.write("### 📈 Sentiment Distribution")
                fig = px.pie(processed_df, names='Sentiment', hole=0.5,
                             color='Sentiment',
                             color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f1c40f'})
                fig.update_traces(textposition='outside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("The CSV must have a 'text' column.")
    except Exception as e:
        st.error(f"An error occurred: {e}")

st.divider()
st.caption("Built with Python & Streamlit")