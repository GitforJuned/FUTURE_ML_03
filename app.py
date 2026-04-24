"""
Resume Screening System - Streamlit Web UI
A simple web interface for the ML-based resume screening system.
"""

import streamlit as st
import pandas as pd
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from resume_screening_system import screen_resumes, parse_job_description, parse_resume

# Page configuration
st.set_page_config(
    page_title="Resume Screening System",
    page_icon="📋",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stTextArea textarea {
        font-size: 14px;
    }
    .success-box {
        padding: 15px;
        background-color: #d4edda;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
    }
    .warning-box {
        padding: 15px;
        background-color: #fff3cd;
        border-radius: 5px;
        border: #ffeeba;
    }
</style>
""", unsafe_allow_html=True)


def main():
    st.title("📋 Resume Screening & Ranking System")
    st.markdown("### ML-Based Candidate Screening for Job Roles")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Scoring weights
    st.sidebar.subheader("Scoring Weights")
    skill_weight = st.sidebar.slider("Skill Match Weight", 0.0, 1.0, 0.4, 0.05)
    tfidf_weight = st.sidebar.slider("TF-IDF Weight", 0.0, 1.0, 0.3, 0.05)
    keyword_weight = st.sidebar.slider("Keyword Overlap Weight", 0.0, 1.0, 0.3, 0.05)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("1. Job Description")
        job_description = st.text_area(
            "Paste job description here:",
            height=300,
            placeholder="Enter job requirements, required skills, experience needed..."
        )
        
        # Sample job description button
        if st.button("📝 Load Sample Job Description"):
            sample_job = """Software Engineer - Data Science Team

We are looking for a talented Software Engineer to join our Data Science team.

Required Skills:
- Must have: Python, Machine Learning, TensorFlow or PyTorch
- Experience with SQL and databases (MySQL, PostgreSQL)
- Strong programming skills in Java or C++
- Experience with cloud platforms (AWS or Azure)
- Knowledge of Docker and Kubernetes
- Familiarity with Git and CI/CD pipelines

Preferred Qualifications:
- Experience with big data technologies (Spark, Hadoop)
- Knowledge of REST APIs and GraphQL
- Strong communication and teamwork skills
- Experience with Agile methodologies

Requirements:
- Bachelor's degree in Computer Science or related field
- Minimum 3+ years of experience in software development
- Experience with data analysis and visualization"""
            st.session_state['job_description'] = sample_job
            st.rerun()
        
        if 'job_description' in st.session_state:
            job_description = st.session_state['job_description']
    
    with col2:
        st.header("2. Upload Resumes")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload resume files (.txt)",
            type=['txt'],
            accept_multiple_files=True
        )
        
        # Alternative: paste resume text
        st.markdown("**Or paste resume text:**")
        resume_text = st.text_area("Paste resume here:", height=150)
        
        # Sample resumes button
        if st.button("📄 Load Sample Resumes"):
            st.session_state['use_samples'] = True
            st.rerun()
    
    # Process resumes
    resumes = []
    
    # Handle uploaded files
    if uploaded_files:
        for uploaded_file in uploaded_files:
            text = uploaded_file.getvalue().decode("utf-8")
            name = uploaded_file.name.replace(".txt", "").replace("_", " ").title()
            resumes.append({'name': name, 'text': text})
    
    # Handle pasted resume
    if resume_text:
        resumes.append({'name': 'Candidate', 'text': resume_text})
    
    # Handle sample resumes
    if 'use_samples' in st.session_state:
        sample_dir = os.path.join(os.path.dirname(__file__), 'sample_data')
        sample_files = ['john_smith.txt', 'mike_chen.txt', 'sarah_johnson.txt']
        
        for filename in sample_files:
            filepath = os.path.join(sample_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    name = filename.replace('.txt', '').replace('_', ' ').title()
                    resumes.append({'name': name, 'text': f.read()})
        
        # Load sample job description if not already set
        if not job_description:
            sample_job_path = os.path.join(sample_dir, 'job_description.txt')
            if os.path.exists(sample_job_path):
                with open(sample_job_path, 'r') as f:
                    job_description = f.read()
                    st.session_state['job_description'] = job_description
    
    # Screen button
    st.markdown("---")
    
    if st.button("🔍 Screen Resumes", type="primary", use_container_width=True):
        if not job_description:
            st.error("Please enter a job description!")
            return
        
        if not resumes:
            st.error("Please upload resumes or paste resume text!")
            return
        
        with st.spinner("Processing resumes..."):
            # Parse job description
            job_info = parse_job_description(job_description)
            
            # Screen resumes
            results_df, _ = screen_resumes(job_description, resumes)
        
        # Display results
        st.success(f"✅ Screened {len(resumes)} resumes successfully!")
        
        # Summary metrics
        st.subheader("📊 Results Summary")
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Candidates", len(resumes))
        with col_b:
            top_score = results_df['Final Score'].max() if len(results_df) > 0 else 0
            st.metric("Top Score", f"{top_score:.1f}%")
        with col_c:
            avg_score = results_df['Final Score'].mean() if len(results_df) > 0 else 0
            st.metric("Average Score", f"{avg_score:.1f}%")
        
        # Job requirements
        with st.expander("📋 Job Requirements Detected"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Required Skills:**")
                st.write(", ".join(job_info['all_required_skills'][:15]) + "...")
            with col2:
                st.write(f"**Experience:** {job_info['experience_years']}")
                st.write(f"**Education:** {', '.join(job_info['education_requirements'])}")
        
        # Results table
        st.subheader("🏆 Ranked Candidates")
        
        # Display each candidate
        for idx, row in results_df.iterrows():
            with st.container():
                st.markdown(f"### #{row['Rank']} {row['Candidate']}")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Final Score", f"{row['Final Score']}%")
                with col2:
                    st.metric("Skill Match", f"{row['Skill Match']}%")
                with col3:
                    st.metric("Text Similarity", f"{row['Text Similarity']}%")
                with col4:
                    st.metric("Keyword Overlap", f"{row['Keyword Overlap']}%")
                
                # Skills details
                col_left, col_right = st.columns(2)
                with col_left:
                    st.write("✅ **Matched Skills:**")
                    matched = row['Matched Skills'] if isinstance(row['Matched Skills'], list) else []
                    if matched:
                        st.write(", ".join(matched))
                    else:
                        st.write("None")
                with col_right:
                    st.write("❌ **Missing Skills:**")
                    missing = row['Missing Skills'] if isinstance(row['Missing Skills'], list) else []
                    if missing:
                        st.write(", ".join(missing[:10]) + ("..." if len(missing) > 10 else ""))
                    else:
                        st.write("None")
                
                st.markdown("---")
        
        # Download results
        csv = results_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="resume_screening_results.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()