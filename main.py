"""
Resume Matching Engine
Redrob AI Campus Hackathon — Individual Competition

Author : Pranit Akash
Email  : pranit.dot.akash@gmail.com

Normalizes resume skills, computes TF-IDF vectors, builds JD binary vectors,
and ranks Top 3 candidates per JD via cosine similarity.

Standard libraries only (math, collections).
"""

__author__ = "Pranit Akash"
__email__ = "pranit.dot.akash@gmail.com"

import math
from collections import OrderedDict

# ============================================================
# SKILL_ALIASES — Use Exactly As Provided (do not modify)
# ============================================================

SKILL_ALIASES = {
    # Languages
    "python": "python",
    "python3": "python",
    "java": "java",

    "javascript": "javascript",
    "javascrpt": "javascript",
    "js": "javascript",

    "typescript": "typescript",
    "typescipt": "typescript",

    "c++": "cpp",
    "cpp": "cpp",
    "c": "c",
    "kotlin": "kotlin",

    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",

    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",

    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",

    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",

    "feature engineering": "feature_engineering",

    "statistics": "statistics",
    "stats": "statistics",

    "regression": "regression",
    "clustering": "clustering",

    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",

    "pandas": "pandas",
    "numpy": "numpy",

    # Web — Frontend
    "react": "react",
    "reactjs": "react",
    "react.js": "react",

    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",

    "redux": "redux",
    "tailwind": "tailwind",

    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",

    "jest": "jest",
    "graphql": "graphql",

    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",

    "flask": "flask",

    "spring boot": "spring_boot",
    "springboot": "spring_boot",

    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",

    "microservices": "microservices",

    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",

    "postgresql": "postgresql",
    "postgres": "postgresql",

    "mongodb": "mongodb",
    "redis": "redis",

    # DevOps / Cloud
    "docker": "docker",

    "kubernetes": "kubernetes",
    "Kubernetes": "kubernetes",
    "k8s": "kubernetes",

    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",

    "aws": "aws",

    # Mobile
    "android": "android",
    "firebase": "firebase",

    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",

    "data structure": "data_structures",
    "data structures": "data_structures",

    "competitive programming": "competitive_programming",

    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

# ============================================================
# DATA — 10 Resumes
# ============================================================

RESUMES = [
    {"id": "01", "name": "Arjun Sharma",     "raw_skills": "Python, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair",       "raw_skills": "JavaScript, Reactjs, Node.JS, MongoDB, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta",      "raw_skills": "Java, Spring Boot, MySQL, Microservices, Docker, kubernetes"},
    {"id": "04", "name": "Sneha Patel",      "raw_skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh",     "raw_skills": "C++, Algorithms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan",  "raw_skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta",      "raw_skills": "Python, Sklearn, XGBoost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao",      "raw_skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar",     "raw_skills": "Reactjs, TypeScript, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer",       "raw_skills": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

# ============================================================
# DATA — 3 Job Descriptions
# ============================================================

JOB_DESCRIPTIONS = [
    {
        "id": "JD-1",
        "company": "Kakao",
        "role": "ML Engineer",
        "required": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "preferred": "NLP, BERT, Feature Engineering, Statistics",
    },
    {
        "id": "JD-2",
        "company": "Naver",
        "role": "Backend Engineer",
        "required": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "preferred": "REST API, CI/CD, Redis",
    },
    {
        "id": "JD-3",
        "company": "Line",
        "role": "Frontend Engineer",
        "required": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "preferred": "Node.js, GraphQL, Redux, Jest, AWS",
    },
]

# ============================================================
# STEP 1 & 2: Normalize + Deduplicate Skills
# ============================================================

def normalize_skills(raw_skills_str):
    """
    Split on commas, lowercase, match multi-word phrases first,
    then single tokens. Discard unknowns. Return deduplicated list.
    """
    # Split on commas and strip/lowercase each token
    tokens = [t.strip().lower() for t in raw_skills_str.split(",")]

    # Build list of multi-word alias keys (2+ words), sorted longest first
    multi_word_keys = sorted(
        [k for k in SKILL_ALIASES if " " in k or "/" in k or "-" in k],
        key=len,
        reverse=True,
    )

    canonical_skills = []

    for token in tokens:
        mapped = None

        # Try multi-word / special-character phrases first (exact match on the full token)
        for mw_key in multi_word_keys:
            if token == mw_key:
                mapped = SKILL_ALIASES[mw_key]
                break

        # If no multi-word match, try direct single-token lookup
        if mapped is None:
            if token in SKILL_ALIASES:
                mapped = SKILL_ALIASES[token]

        # Discard if not in alias map
        if mapped is not None:
            canonical_skills.append(mapped)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for s in canonical_skills:
        if s not in seen:
            seen.add(s)
            deduped.append(s)

    return deduped

# ============================================================
# STEP 3: Build Vocabulary
# ============================================================

def build_vocabulary(all_resume_skills):
    """
    Collect all unique canonical skills across all resumes,
    sort alphabetically.
    """
    vocab_set = set()
    for skills in all_resume_skills:
        vocab_set.update(skills)
    return sorted(vocab_set)

# ============================================================
# STEP 4: Compute TF-IDF Vectors for Resumes
# ============================================================

def compute_tf(skills):
    """
    After deduplication, each skill appears once.
    TF = 1 / N where N = total unique skills in the resume.
    """
    n = len(skills)
    return {skill: 1.0 / n for skill in skills}


def compute_idf(all_resume_skills, vocabulary):
    """
    IDF(skill) = ln(10 / df(skill))
    df = number of resumes containing that skill.
    Total resumes = 10, natural log, no smoothing.
    """
    total_docs = len(all_resume_skills)  # 10
    idf = {}
    for skill in vocabulary:
        df = sum(1 for resume_skills in all_resume_skills if skill in resume_skills)
        if df > 0:
            idf[skill] = math.log(total_docs / df)
        else:
            idf[skill] = 0.0
    return idf


def compute_tfidf_vector(skills, idf, vocabulary):
    """
    Build a TF-IDF vector aligned to the vocabulary order.
    """
    tf = compute_tf(skills)
    vector = []
    for skill in vocabulary:
        if skill in tf:
            vector.append(tf[skill] * idf[skill])
        else:
            vector.append(0.0)
    return vector

# ============================================================
# STEP 5: Build JD Binary Vectors
# ============================================================

def normalize_jd_skills(jd):
    """
    Normalize required + preferred skills through SKILL_ALIASES.
    Return deduplicated set of canonical skills.
    """
    raw = jd["required"] + ", " + jd["preferred"]
    return normalize_skills(raw)


def build_jd_binary_vector(jd_skills, vocabulary):
    """
    Binary vector: 1 if skill in JD, 0 otherwise.
    Only skills present in the vocabulary are considered.
    """
    jd_set = set(jd_skills)
    return [1.0 if skill in jd_set else 0.0 for skill in vocabulary]

# ============================================================
# STEP 6: Cosine Similarity & Ranking
# ============================================================

def cosine_similarity(vec_a, vec_b):
    """
    Cosine(A, B) = (A · B) / (|A| * |B|)
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    print("=" * 60)
    print("  Resume Matching Engine")
    print("  Redrob AI Campus Hackathon")
    print("  Built by: Pranit Akash")
    print("  Email   : pranit.dot.akash@gmail.com")
    print("=" * 60)

    # --- Step 1 & 2: Normalize and deduplicate ---
    print("=" * 60)
    print("STEP 1 & 2: Skill Normalization + Deduplication")
    print("=" * 60)

    all_resume_skills = []
    for r in RESUMES:
        skills = normalize_skills(r["raw_skills"])
        all_resume_skills.append(skills)
        print(f"  {r['id']} {r['name']:20s} -> {skills}")

    # --- Step 3: Build vocabulary ---
    print("\n" + "=" * 60)
    print("STEP 3: Vocabulary Construction")
    print("=" * 60)

    vocabulary = build_vocabulary(all_resume_skills)
    print(f"  Vocabulary size: {len(vocabulary)}")
    print(f"  Skills: {vocabulary}")

    # --- Step 4: TF-IDF ---
    print("\n" + "=" * 60)
    print("STEP 4: TF-IDF Computation")
    print("=" * 60)

    idf = compute_idf(all_resume_skills, vocabulary)
    print("\n  IDF values:")
    for skill in vocabulary:
        print(f"    {skill:30s} -> IDF = {idf[skill]:.6f}")

    resume_vectors = []
    for i, r in enumerate(RESUMES):
        vec = compute_tfidf_vector(all_resume_skills[i], idf, vocabulary)
        resume_vectors.append(vec)

    print("\n  TF-IDF vectors (non-zero entries only):")
    for i, r in enumerate(RESUMES):
        nonzero = [(vocabulary[j], resume_vectors[i][j])
                    for j in range(len(vocabulary)) if resume_vectors[i][j] > 0]
        print(f"  {r['id']} {r['name']:20s} -> {nonzero}")

    # --- Step 5: JD Binary Vectors ---
    print("\n" + "=" * 60)
    print("STEP 5: JD Binary Vectors")
    print("=" * 60)

    jd_vectors = []
    jd_skills_list = []
    for jd in JOB_DESCRIPTIONS:
        jd_skills = normalize_jd_skills(jd)
        jd_skills_list.append(jd_skills)
        jd_vec = build_jd_binary_vector(jd_skills, vocabulary)
        jd_vectors.append(jd_vec)

        skills_in_vocab = [s for s in jd_skills if s in vocabulary]
        skills_not_in_vocab = [s for s in jd_skills if s not in vocabulary]
        print(f"\n  {jd['id']} — {jd['company']} ({jd['role']})")
        print(f"    Canonical skills: {jd_skills}")
        print(f"    In vocabulary:    {skills_in_vocab}")
        if skills_not_in_vocab:
            print(f"    NOT in vocab (ignored): {skills_not_in_vocab}")

    # --- Step 6: Cosine Similarity & Ranking ---
    print("\n" + "=" * 60)
    print("STEP 6: Cosine Similarity & Ranking")
    print("=" * 60)

    for j, jd in enumerate(JOB_DESCRIPTIONS):
        print(f"\n  {jd['id']} — {jd['company']} ({jd['role']})")

        scores = []
        for i, r in enumerate(RESUMES):
            sim = cosine_similarity(resume_vectors[i], jd_vectors[j])
            scores.append((r["name"], sim))
            print(f"    {r['name']:20s} -> {sim:.6f}")

        # Sort by score descending, then alphabetically for ties
        scores.sort(key=lambda x: (-x[1], x[0]))

        top3 = scores[:3]
        print(f"  Top 3: {', '.join(f'{name}({score:.2f})' for name, score in top3)}")

    # --- Final Output ---
    print("\n" + "=" * 60)
    print("FINAL OUTPUT")
    print("=" * 60)

    for j, jd in enumerate(JOB_DESCRIPTIONS):
        scores = []
        for i, r in enumerate(RESUMES):
            sim = cosine_similarity(resume_vectors[i], jd_vectors[j])
            scores.append((r["name"], sim))

        scores.sort(key=lambda x: (-x[1], x[0]))
        top3 = scores[:3]

        print(f"\n{jd['id']} — {jd['company']} ({jd['role']})")
        print(", ".join(f"{name}({score:.2f})" for name, score in top3))

    print("\n" + "=" * 60)
    print("  Built by: Pranit Akash")
    print("  Email   : pranit.dot.akash@gmail.com")
    print("=" * 60)


if __name__ == "__main__":
    main()
