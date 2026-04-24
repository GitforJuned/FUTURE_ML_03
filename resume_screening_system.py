"""
Resume Screening System - Main Module
ML-based system to automatically screen and rank resumes based on job role requirements.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import re
import os
from collections import Counter

# NLP Libraries
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ML Libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except:
    os.system('python -m spacy download en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')

# ============== SKILL DATABASES ==============
TECHNICAL_SKILLS = {
    'programming_languages': [
        'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust',
        'typescript', 'php', 'swift', 'kotlin', 'scala', 'r', 'matlab'
    ],
    'web_technologies': [
        'html', 'css', 'react', 'angular', 'vue', 'nodejs', 'django', 'flask',
        'spring', 'asp.net', 'rest', 'graphql', 'ajax', 'bootstrap'
    ],
    'databases': [
        'sql', 'mysql', 'postgresql', 'mongodb', 'oracle', 'redis', 'elasticsearch',
        'cassandra', 'firebase', 'sqlite', 'mariadb', 'dynamodb'
    ],
    'data_science': [
        'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'keras',
        'pandas', 'numpy', 'scikit-learn', 'scipy', 'jupyter', 'tableau',
        'power bi', 'statistics', 'data analysis', 'data visualization'
    ],
    'cloud_devops': [
        'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'terraform',
        'ansible', 'ci/cd', 'git', 'github', 'gitlab', 'devops'
    ],
    'frameworks': [
        'react', 'angular', 'vue', 'django', 'flask', 'spring', 'laravel',
        'rails', '.net', 'express', 'fastapi', 'nextjs', 'nuxt'
    ]
}

SOFT_SKILLS = [
    'communication', 'leadership', 'teamwork', 'problem-solving', 'analytical',
    'time management', 'adaptability', 'creativity', 'critical thinking',
    'project management', 'collaboration', 'presentation', 'negotiation'
]

DOMAIN_SKILLS = {
    'software_engineering': [
        'software development', 'agile', 'scrum', 'oop', 'design patterns',
        'microservices', 'api development', 'system design', 'debugging'
    ],
    'data_engineering': [
        'etl', 'data pipeline', 'spark', 'hadoop', 'airflow', 'data warehouse',
        'big data', 'data modeling', 'sql', 'apache kafka'
    ],
    'data_science': [
        'machine learning', 'deep learning', 'nlp', 'computer vision',
        'predictive modeling', 'a/b testing', 'statistical analysis', 'feature engineering'
    ],
    'web_development': [
        'frontend', 'backend', 'full stack', 'responsive design', 'ui/ux',
        'web services', 'rest api', 'graphql'
    ],
    'devops': [
        'ci/cd', 'infrastructure', 'automation', 'monitoring', 'logging',
        'containerization', 'orchestration', 'security'
    ]
}

# Initialize NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


# ============== TEXT PREPROCESSING ==============
def clean_text(text):
    """Clean and normalize resume text"""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def tokenize_and_lemmatize(text):
    """Tokenize and lemmatize text"""
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token) for token in tokens 
              if token not in stop_words and len(token) > 2]
    return tokens


def extract_entities(text):
    """Extract named entities using spaCy"""
    doc = nlp(text)
    entities = {'organizations': [], 'skills_mentioned': [], 'locations': []}
    
    for ent in doc.ents:
        if ent.label_ == 'ORG':
            entities['organizations'].append(ent.text)
        elif ent.label_ == 'GPE':
            entities['locations'].append(ent.text)
    
    return entities


# ============== SKILL EXTRACTION ==============
def extract_skills(text):
    """Extract skills from resume text"""
    text = text.lower()
    found_skills = {'technical': [], 'soft': [], 'domain': []}
    
    for category, skills in TECHNICAL_SKILLS.items():
        for skill in skills:
            if skill.lower() in text:
                found_skills['technical'].append(skill)
    
    for skill in SOFT_SKILLS:
        if skill.lower() in text:
            found_skills['soft'].append(skill)
    
    for category, skills in DOMAIN_SKILLS.items():
        for skill in skills:
            if skill.lower() in text:
                found_skills['domain'].append(skill)
    
    found_skills['technical'] = list(set(found_skills['technical']))
    found_skills['soft'] = list(set(found_skills['soft']))
    found_skills['domain'] = list(set(found_skills['domain']))
    
    return found_skills


def get_all_extracted_skills(skills_dict):
    """Combine all extracted skills into a single list"""
    all_skills = []
    all_skills.extend(skills_dict.get('technical', []))
    all_skills.extend(skills_dict.get('soft', []))
    all_skills.extend(skills_dict.get('domain', []))
    return list(set(all_skills))


# ============== JOB DESCRIPTION PARSER ==============
def parse_job_description(job_description):
    """Parse job description to extract requirements"""
    cleaned_text = clean_text(job_description)
    required_skills = extract_skills(cleaned_text)
    
    doc = nlp(job_description)
    requirements = []
    requirement_keywords = ['required', 'must have', 'needed', 'essential', 
                            'preferred', 'desired', 'minimum', 'experience']
    
    for sent in doc.sents:
        sent_text = sent.text.lower()
        if any(keyword in sent_text for keyword in requirement_keywords):
            requirements.append(sent.text)
    
    experience_pattern = r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)'
    experience_years = re.findall(experience_pattern, job_description.lower())
    
    education_keywords = ['bachelor', 'master', 'phd', 'degree', 'diploma', 'certification']
    education = [keyword for keyword in education_keywords if keyword in job_description.lower()]
    
    return {
        'raw_text': job_description,
        'cleaned_text': cleaned_text,
        'required_skills': required_skills,
        'all_required_skills': get_all_extracted_skills(required_skills),
        'requirement_sentences': requirements,
        'experience_years': [int(x) for x in experience_years] if experience_years else [],
        'education_requirements': list(set(education))
    }


# ============== RESUME PARSER ==============
def parse_resume(resume_text, candidate_name=None):
    """Parse resume text and extract information"""
    cleaned_text = clean_text(resume_text)
    tokens = tokenize_and_lemmatize(cleaned_text)
    skills = extract_skills(cleaned_text)
    entities = extract_entities(resume_text)
    
    word_count = len(tokens)
    unique_words = len(set(tokens))
    
    email_match = re.search(r'\S+@\S+', resume_text)
    phone_match = re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', resume_text)
    
    return {
        'candidate_name': candidate_name,
        'raw_text': resume_text,
        'cleaned_text': cleaned_text,
        'tokens': tokens,
        'skills': skills,
        'all_skills': get_all_extracted_skills(skills),
        'entities': entities,
        'word_count': word_count,
        'unique_words': unique_words,
        'email': email_match.group(0) if email_match else None,
        'phone': phone_match.group(0) if phone_match else None
    }


# ============== SCORING & RANKING ==============
def calculate_skill_match_score(resume_skills, required_skills):
    """Calculate skill matching score"""
    if not required_skills:
        return 0.0, [], []
    
    resume_skills_set = set([s.lower() for s in resume_skills])
    required_skills_set = set([s.lower() for s in required_skills])
    
    matched_skills = list(resume_skills_set.intersection(required_skills_set))
    missing_skills = list(required_skills_set - resume_skills_set)
    
    if len(required_skills_set) > 0:
        score = len(matched_skills) / len(required_skills_set)
    else:
        score = 0.0
    
    return score, matched_skills, missing_skills


def calculate_tfidf_similarity(resume_text, job_text):
    """Calculate TF-IDF based similarity"""
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    
    try:
        tfidf_matrix = vectorizer.fit_transform([resume_text, job_text])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except:
        return 0.0


def calculate_keyword_overlap(resume_tokens, job_tokens):
    """Calculate keyword overlap score"""
    if not job_tokens:
        return 0.0
    
    resume_set = set(resume_tokens)
    job_set = set(job_tokens)
    
    overlap = len(resume_set.intersection(job_set))
    return overlap / len(job_set) if job_set else 0.0


def rank_candidates(job_description, resumes):
    """Rank candidates based on job requirements"""
    job_parsed = parse_job_description(job_description)
    required_skills = job_parsed['all_required_skills']
    job_tokens = tokenize_and_lemmatize(job_parsed['cleaned_text'])
    
    results = []
    
    for resume in resumes:
        resume_parsed = parse_resume(resume['text'], resume.get('name', 'Unknown'))
        
        skill_score, matched_skills, missing_skills = calculate_skill_match_score(
            resume_parsed['all_skills'], required_skills
        )
        
        tfidf_score = calculate_tfidf_similarity(
            resume_parsed['cleaned_text'], 
            job_parsed['cleaned_text']
        )
        
        keyword_score = calculate_keyword_overlap(
            resume_parsed['tokens'], 
            job_tokens
        )
        
        final_score = (0.4 * skill_score + 0.3 * tfidf_score + 0.3 * keyword_score)
        
        results.append({
            'candidate_name': resume_parsed['candidate_name'],
            'email': resume_parsed['email'],
            'skill_match_score': round(skill_score * 100, 2),
            'tfidf_similarity': round(tfidf_score * 100, 2),
            'keyword_overlap': round(keyword_score * 100, 2),
            'final_score': round(final_score * 100, 2),
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'all_skills': resume_parsed['all_skills'],
            'technical_skills': resume_parsed['skills']['technical'],
            'soft_skills': resume_parsed['skills']['soft'],
            'domain_skills': resume_parsed['skills']['domain']
        })
    
    results.sort(key=lambda x: x['final_score'], reverse=True)
    
    for i, result in enumerate(results):
        result['rank'] = i + 1
    
    return results, job_parsed


def screen_resumes(job_description, resume_list):
    """
    Main function to screen resumes.
    
    Args:
        job_description: str - The job description text
        resume_list: list - List of dictionaries with 'name' and 'text' keys
    
    Returns:
        tuple: (DataFrame with ranked candidates, job info dict)
    """
    results, job_info = rank_candidates(job_description, resume_list)
    
    results_df = pd.DataFrame([
        {
            'Rank': r['rank'],
            'Candidate': r['candidate_name'],
            'Email': r['email'],
            'Final Score': r['final_score'],
            'Skill Match': r['skill_match_score'],
            'Text Similarity': r['tfidf_similarity'],
            'Keyword Overlap': r['keyword_overlap'],
            'Matched Skills': ', '.join(r['matched_skills']),
            'Missing Skills': ', '.join(r['missing_skills']),
            'All Skills': ', '.join(r['all_skills'])
        }
        for r in results
    ])
    
    return results_df, job_info


# ============== FILE PARSING UTILITIES ==============
def parse_txt_file(file_path):
    """Parse a text file resume"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def parse_docx_file(file_path):
    """Parse a DOCX file resume"""
    try:
        import docx
        doc = docx.Document(file_path)
        return '\\n'.join([para.text for para in doc.paragraphs])
    except ImportError:
        print("python-docx not installed. Install with: pip install python-docx")
        return ""


def parse_pdf_file(file_path):
    """Parse a PDF file resume"""
    try:
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            return '\\n'.join([page.extract_text() for page in pdf.pages])
    except ImportError:
        print("pdfplumber not installed. Install with: pip install pdfplumber")
        return ""


def load_resumes_from_folder(folder_path, file_extensions=['.txt', '.docx', '.pdf']):
    """Load all resumes from a folder"""
    resumes = []
    
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in file_extensions:
                file_path = os.path.join(root, file)
                candidate_name = os.path.splitext(file)[0].replace('_', ' ').title()
                
                try:
                    if ext == '.txt':
                        text = parse_txt_file(file_path)
                    elif ext == '.docx':
                        text = parse_docx_file(file_path)
                    elif ext == '.pdf':
                        text = parse_pdf_file(file_path)
                    
                    if text.strip():
                        resumes.append({'name': candidate_name, 'text': text})
                except Exception as e:
                    print(f"Error parsing {file}: {e}")
    
    return resumes


# ============== MAIN EXECUTION ==============
if __name__ == "__main__":
    # Example job description
    JOB_DESCRIPTION = """
    Software Engineer - Data Science Team
    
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
    - Experience with data analysis and visualization
    """
    
    # Example resumes
    SAMPLE_RESUMES = [
        {
            'name': 'John Smith',
            'text': """
            John Smith - Software Engineer
            Email: john.smith@email.com
            
            SUMMARY: Experienced Software Engineer with 5 years of experience in data science and machine learning.
            Proficient in Python, TensorFlow, and SQL.
            
            SKILLS: Python, TensorFlow, PyTorch, Machine Learning, SQL, MySQL, PostgreSQL, AWS, Docker, Git
            """
        },
        {
            'name': 'Sarah Johnson',
            'text': """
            Sarah Johnson - Data Scientist
            Email: sarah.j@email.com
            
            SUMMARY: Data Scientist with 3 years of experience in predictive modeling and data analysis.
            Expert in Python, R, and machine learning.
            
            SKILLS: Python, R, Machine Learning, Deep Learning, SQL, MongoDB, Tableau
            """
        },
        {
            'name': 'Mike Chen',
            'text': """
            Mike Chen - Full Stack Developer
            Email: mike.chen@email.com
            
            SUMMARY: Full Stack Developer with 4 years of experience in web development.
            Proficient in JavaScript, React, Node.js, and MongoDB.
            
            SKILLS: JavaScript, React, Node.js, MongoDB, HTML, CSS, Git
            """
        }
    ]
    
    # Run screening
    print("Running resume screening...")
    results_df, job_info = screen_resumes(JOB_DESCRIPTION, SAMPLE_RESUMES)
    
    print("\\nJob Requirements:")
    print(f"Required Skills: {', '.join(job_info['all_required_skills'])}")
    
    print("\\nRanked Candidates:")
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv('ranked_candidates.csv', index=False)
    print("\\nResults saved to ranked_candidates.csv")