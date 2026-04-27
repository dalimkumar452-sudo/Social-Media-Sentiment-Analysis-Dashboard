# 📊 Social Media Sentiment Analysis Dashboard

An end-to-end Machine Learning powered dashboard designed to analyze public sentiment from social media text in real-time. This project uses **Natural Language Processing (NLP)** to classify opinions as **Positive**, **Negative**, or **Neutral**.

---

## 🚀 Project Overview
In the era of social media, brands need to monitor customer feedback constantly. This tool automates the process by:
- Preprocessing raw social media text (Cleaning, Tokenization, Lemmatization).
- Converting text to numerical data using **TF-IDF Vectorization**.
- Predicting sentiment using a **Logistic Regression** model.
- Providing an interactive **Streamlit** dashboard for real-time and bulk analysis.

---

## 📸 Screenshots

### 🏠 Dashboard Overview
![Dashboard Home](images/dashboard_home.png.png)

### 📈 Bulk Sentiment Distribution
![Bulk Analysis](images/bulk_analysis_chart.png.png)

---

## 🛠️ Tech Stack
- **Language:** Python 3.11
- **Machine Learning:** Scikit-learn (Logistic Regression, TF-IDF)
- **Natural Language Processing:** NLTK (Stopwords, WordNet)
- **Data Handling:** Pandas, NumPy
- **Dashboard:** Streamlit
- **Visualization:** Plotly Express

---

## 📂 Project Structure
```text
Social-Media-Sentiment-Dashboard/
│
├── data/               # Raw and sample CSV datasets
├── images/             # Screenshots for documentation
├── models/             # Saved .pkl files (Model & Vectorizer)
├── src/                # Source scripts
│   ├── preprocess.py   # Text cleaning logic
│   └── train_model.py  # ML training pipeline
├── app.py              # Main Streamlit Dashboard
├── requirements.txt    # Project dependencies
├── test.csv            # Sample data for simulation
└── README.md           # Documentation
⚙️ Installation & Usage
1. Clone the Repository
Bash
git clone [https://github.com/dalimkumar452-sudo/Social-Media-Sentiment-Dashboard.git](https://github.com/dalimkumar452-sudo/Social-Media-Sentiment-Dashboard.git)
cd Social-Media-Sentiment-Dashboard
2. Set Up Virtual Environment
PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
3. Install Dependencies
Bash
pip install -r requirements.txt
4. Train the Model
Bash
python src/train_model.py
5. Run the Dashboard
Bash
streamlit run app.py
🧠 Learning Outcomes
Developed a complete NLP pipeline from scratch.

Handled real-world data issues like Encoding (UnicodeDecodeError).

Built and deployed a Streamlit Web App with interactive Plotly charts.

Learned the importance of Caching to optimize dashboard performance.

👤 Author
Dalim Kumar 🎓 Student at I. K. Gujral Punjab Technical University (IKGPTU)

🔗 LinkedIn: linkedin.com/in/dalim-kumar-612038402

📂 GitHub: github.com/dalimkumar452-sudo

📧 Email: dalimkumar452@gmail.com

This project was built as part of a Proof of Work for Data Science and Machine Learning roles.