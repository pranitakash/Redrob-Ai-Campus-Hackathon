# Resume Matching Engine

**Redrob AI Campus Hackathon — Individual Competition**

**Author:** Pranit Akash  
**Email:** pranit.dot.akash@gmail.com

## Overview

A program that matches candidates to job descriptions using TF-IDF and cosine similarity. Given 10 resumes and 3 Korean tech company JDs (Kakao, Naver, Line), it ranks the Top 3 candidates per JD.

## How to Run

```bash
python main.py
```

## Pipeline

1. **Skill Normalization** — Split, lowercase, apply alias mapping, discard unknowns
2. **Deduplication** — Remove duplicate canonical skills per resume
3. **Vocabulary Construction** — Alphabetically sorted unique skills across all resumes
4. **TF-IDF Computation** — Term Frequency × Inverse Document Frequency (standard libraries only)
5. **JD Binary Vectors** — Binary vectors over the shared vocabulary
6. **Cosine Similarity & Ranking** — Top 3 per JD, ties broken alphabetically

## Constraints

- Standard libraries only (`math`, `collections`)
- No external libraries (numpy, pandas, scikit-learn, etc.)
- Fixed SKILL_ALIASES mapping (not modified)

## Results

```
JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```
