# ==============================
# Job Recommendation System
# ==============================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="AI Job Recommender",
    page_icon="💼",
    layout="wide"
)

# --------------------------------
# LIGHT COLORFUL UI STYLING
# --------------------------------
st.markdown("""
    <style>
    .main {
        background-color: #f4f9ff;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 16px;
    }
    .stTextInput>div>div>input {
        background-color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

st.title("💼 AI-Powered Job Recommendation System")
st.write("Get personalized job recommendations based on your skills and interests.")

# --------------------------------
# SAMPLE JOB DATASET
# --------------------------------
data = {
    "Job Title": [
        "Data Scientist",
        "Machine Learning Engineer",
        "Web Developer",
        "Frontend Developer",
        "Backend Developer",
        "AI Research Assistant",
        "Software Engineer",
        "Business Analyst",
        "Data Analyst",
        "Cloud Engineer"
    ],
    "Skills": [
        "python machine learning data analysis statistics",
        "python deep learning tensorflow pytorch",
        "html css javascript react",
        "html css javascript ui ux",
        "python django flask api sql",
        "python research ai deep learning",
        "java c++ problem solving algorithms",
        "excel sql business intelligence",
        "python sql data visualization",
        "aws cloud devops linux networking"
    ],
    "Location": [
        "Chennai", "Bangalore", "Mumbai", "Delhi",
        "Chennai", "Hyderabad", "Pune", "Mumbai",
        "Chennai", "Bangalore"
    ],
    "Experience Level": [
        "Entry", "Mid", "Entry", "Entry",
        "Mid", "Entry", "Mid", "Entry",
        "Entry", "Mid"
    ]
}

df = pd.DataFrame(data)

# --------------------------------
# USER INPUT SECTION
# --------------------------------
st.subheader("🧑 Enter Your Details")

col1, col2 = st.columns(2)

with col1:
    user_skills = st.text_area("Enter Your Skills (comma separated):")

with col2:
    location_filter = st.selectbox(
        "Preferred Location",
        ["Any"] + sorted(df["Location"].unique().tolist())
    )

experience_filter = st.selectbox(
    "Experience Level",
    ["Any"] + sorted(df["Experience Level"].unique().tolist())
)

top_n = st.slider("Number of Recommendations", 1, 5, 3)

# --------------------------------
# RECOMMENDATION LOGIC
# --------------------------------
def recommend_jobs(user_input, location, experience, top_n):
    
    if user_input.strip() == "":
        return pd.DataFrame()

    # Apply filters
    filtered_df = df.copy()

    if location != "Any":
        filtered_df = filtered_df[filtered_df["Location"] == location]

    if experience != "Any":
        filtered_df = filtered_df[filtered_df["Experience Level"] == experience]

    if filtered_df.empty:
        return pd.DataFrame()

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(filtered_df["Skills"])

    user_vector = vectorizer.transform([user_input.lower()])

    # Cosine Similarity
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)

    filtered_df = filtered_df.copy()
    filtered_df["Similarity Score"] = similarity_scores[0]

    recommendations = filtered_df.sort_values(
        by="Similarity Score",
        ascending=False
    ).head(top_n)

    return recommendations

# --------------------------------
# BUTTON ACTION
# --------------------------------
if st.button("🔍 Get Recommendations"):
    
    results = recommend_jobs(user_skills, location_filter, experience_filter, top_n)

    if results.empty:
        st.warning("No matching jobs found. Try different filters or skills.")
    else:
        st.success("Top Job Matches For You:")
        st.dataframe(results[["Job Title", "Location", "Experience Level", "Similarity Score"]])

        # Download option
        csv = results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="job_recommendations.csv",
            mime="text/csv",
        )

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("---")
st.markdown("Made with ❤️ using Python & Machine Learning")