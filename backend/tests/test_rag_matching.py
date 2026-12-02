from app.services.rag_matcher import RAGInternshipMatcher


def test_rag_matcher_returns_highest_similarity_for_skill_match():
    matcher = RAGInternshipMatcher()

    candidate = {
        "summary": "Software engineering intern with strong Python, FastAPI, SQL, and data analysis skills.",
        "skills": ["Python", "FastAPI", "SQL", "Machine Learning", "Data Analysis"],
        "education": ["B.Tech in Computer Science"],
        "experience": ["Built backend services and dashboards"],
        "projects": ["AI internship tracking platform"],
        "certifications": ["Google Data Analytics"],
        "career_recommendation": "Backend Developer"
    }

    internships = [
        {
            "id": 1,
            "title": "Backend Developer Intern",
            "company": "OpenAI Labs",
            "description": "Build Python backend services, APIs, and database logic for enterprise systems.",
            "required_skills": "Python, FastAPI, SQL, REST APIs",
            "preferred_skills": "Machine Learning, Docker",
            "education_requirements": "B.Tech or equivalent",
            "experience_requirements": "0-1 years",
            "location": "Hyderabad",
            "work_mode": "Hybrid",
            "duration": "6 months",
            "status": "active"
        },
        {
            "id": 2,
            "title": "Data Analyst Intern",
            "company": "InsightWorks",
            "description": "Analyze customer data and generate reports using SQL and dashboards.",
            "required_skills": "SQL, Data Analysis, Excel",
            "preferred_skills": "Python, Tableau",
            "education_requirements": "Any degree",
            "experience_requirements": "Freshers can apply",
            "location": "Remote",
            "work_mode": "Remote",
            "duration": "3 months",
            "status": "active"
        }
    ]

    result = matcher.match_candidate(candidate, internships, top_k=2)

    assert len(result["recommendations"]) >= 1
    assert result["recommendations"][0]["internship_id"] == 1
    assert result["recommendations"][0]["match_percentage"] >= 70


def test_rag_matcher_handles_missing_fields_gracefully():
    matcher = RAGInternshipMatcher()

    candidate = {
        "summary": "Student with interest in AI and machine learning.",
        "skills": ["Python", "Machine Learning"],
        "education": [],
        "experience": [],
        "projects": [],
        "certifications": [],
        "career_recommendation": "AI Engineer"
    }

    internships = [
        {
            "id": 10,
            "title": "Generative AI Intern",
            "company": "CortexAI",
            "description": "Work on LLM workflows, prompt engineering, and AI experiments.",
            "required_skills": "Python, Machine Learning, NLP",
            "preferred_skills": "LLMs, PyTorch",
            "education_requirements": "B.Tech",
            "experience_requirements": "0-1 years",
            "location": "Bengaluru",
            "work_mode": "Onsite",
            "duration": "6 months",
            "status": "active"
        }
    ]

    result = matcher.match_candidate(candidate, internships, top_k=1)

    assert result["recommendations"][0]["internship_id"] == 10
    assert result["recommendations"][0]["match_percentage"] >= 40


def test_rag_multi_profile_grounded_dataset_matching():
    """Verify RAG matcher accurately maps diverse student profiles to ground-truth catalog without hallucinations."""
    from app.services.internship_dataset import load_demo_internships
    matcher = RAGInternshipMatcher()
    all_internships = load_demo_internships()

    profiles_to_test = [
        {
            "role_name": "Backend Engineer",
            "candidate": {
                "summary": "Backend specialist focused on Python microservices, FastAPI REST APIs, SQL, and Docker containerization.",
                "skills": ["Python", "FastAPI", "SQL", "REST APIs", "Docker", "Git", "PostgreSQL"],
                "education": ["B.Tech Computer Science"],
                "experience": ["Developed scalable microservices with FastAPI and PostgreSQL"],
                "projects": ["Distributed task queue in Python"],
                "certifications": ["AWS Certified Cloud Practitioner"],
                "career_recommendation": "Backend Developer"
            },
            "expected_top_role": "Backend Developer Intern",
            "expected_top_company": "OpenAI Labs"
        },
        {
            "role_name": "Generative AI Engineer",
            "candidate": {
                "summary": "AI/ML researcher and engineer proficient in LLM prompt engineering, RAG pipelines, LangChain, and vector databases.",
                "skills": ["Python", "Machine Learning", "NLP", "LLMs", "LangChain", "Vector Databases", "PyTorch"],
                "education": ["M.Tech Artificial Intelligence"],
                "experience": ["Built conversational agents with RAG retrieval"],
                "projects": ["Vector search and embeddings pipeline"],
                "certifications": ["Deep Learning Specialization"],
                "career_recommendation": "Generative AI Engineer"
            },
            "expected_top_role": "Generative AI & LLM Intern",
            "expected_top_company": "CortexAI Systems"
        },
        {
            "role_name": "Full Stack Developer",
            "candidate": {
                "summary": "Full stack web developer experienced in building modern UIs with React, JavaScript, Node.js, HTML, and CSS.",
                "skills": ["JavaScript", "React", "Node.js", "HTML", "CSS", "SQL", "Git", "TypeScript"],
                "education": ["B.E. Information Technology"],
                "experience": ["Created responsive single page web applications"],
                "projects": ["SaaS dashboard in React and Node.js"],
                "certifications": ["Meta Front-End Developer"],
                "career_recommendation": "Full Stack Developer"
            },
            "expected_top_role": "Full Stack Developer Intern",
            "expected_top_company": "TechNova Cloud"
        }
    ]

    for test_case in profiles_to_test:
        res = matcher.match_candidate(test_case["candidate"], all_internships, top_k=3)
        recs = res.get("recommendations", [])
        assert len(recs) >= 1, f"No recommendations returned for {test_case['role_name']}"
        top = recs[0]
        assert top["title"] == test_case["expected_top_role"], (
            f"Expected top title '{test_case['expected_top_role']}', got '{top['title']}' for {test_case['role_name']}"
        )
        assert top["company"] == test_case["expected_top_company"], (
            f"Expected top company '{test_case['expected_top_company']}', got '{top['company']}'"
        )
        assert top["match_percentage"] >= 65, (
            f"Expected >= 65% match for {test_case['role_name']}, got {top['match_percentage']}%"
        )


def test_career_assistant_guardrail_rejections():
    """Verify Module 8 strictly rejects non-career queries while permitting career and platform queries."""
    from app.services.groq_service import check_out_of_scope, chat_career_assistant, OUT_OF_SCOPE_REJECTION

    # Out of scope queries must be caught and rejected
    rejected_queries = [
        "Who is the Prime Minister of India?",
        "Tell me about Vijay Thalapathy's latest movie",
        "What is the weather forecast in Mumbai?",
        "Who won the cricket match yesterday?",
        "Can you give me a recipe for chocolate cake?"
    ]

    for q in rejected_queries:
        is_out, matched = check_out_of_scope(q)
        assert is_out is True, f"Guardrail failed to flag out-of-scope query: '{q}'"
        resp = chat_career_assistant([{"role": "user", "content": q}])
        assert resp == OUT_OF_SCOPE_REJECTION, f"Expected polite rejection for '{q}'"

    # Valid career & platform queries must NOT be rejected
    allowed_queries = [
        "What is FastAPI and why is it used?",
        "How does the Resume Parsing module work in Career Companion AI?",
        "How do I prepare for a backend developer interview?",
        "What are the 8 modules in Career Companion AI?",
        "Can you review my skills for a software engineering internship?"
    ]

    for q in allowed_queries:
        is_out, _ = check_out_of_scope(q)
        assert is_out is False, f"Guardrail erroneously flagged legitimate query: '{q}'"


def test_product_modules_knowledge_availability():
    """Verify all 8 core modules of Career Companion AI are defined and registered with routes."""
    from app.services.groq_service import PRODUCT_MODULES_KNOWLEDGE

    assert len(PRODUCT_MODULES_KNOWLEDGE) == 8, f"Expected 8 modules, got {len(PRODUCT_MODULES_KNOWLEDGE)}"
    expected_modules = ["module 1", "module 2", "module 3", "module 4", "module 5", "module 6", "module 7", "module 8"]
    for m in expected_modules:
        assert m in PRODUCT_MODULES_KNOWLEDGE, f"Missing {m} in PRODUCT_MODULES_KNOWLEDGE"
        info = PRODUCT_MODULES_KNOWLEDGE[m]
        assert "name" in info and len(info["name"]) > 5
        assert "route" in info and info["route"].startswith("/")
        assert "desc" in info and len(info["desc"]) > 15
