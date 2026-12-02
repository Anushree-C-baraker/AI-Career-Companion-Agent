import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from app.main import app
from app.services.groq_service import (
    classify_assistant_query,
    chat_career_assistant,
    OUT_OF_SCOPE_REJECTION,
)

client = TestClient(app)


def _get_auth_headers():
    email = "module8_scope_tester@example.com"
    password = "Password123!"
    client.post("/auth/register", json={
        "name": "Scope Tester",
        "email": email,
        "password": password,
    })
    res = client.post(
        "/auth/login",
        data={"username": email, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert res.status_code == 200, f"Login failed: {res.text}"
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_disallowed_code_generation_queries_rejected():
    """Disallowed Topic 1: Standalone programming code generation must be rejected."""
    code_requests = [
        "Write a Python program to reverse a string",
        "Generate Java code for binary search",
        "Write a C program to check if a number is prime",
        "Create a JavaScript function to sort an array of objects",
        "Give me HTML and CSS code for a responsive navbar",
        "Write a SQL query to find duplicate emails in a table",
        "Implement merge sort in C++",
        "Write a Python script to scrape job listings",
        "Write a Python program to sort an array for my coding interview",
    ]
    for q in code_requests:
        cls = classify_assistant_query(q)
        assert cls["allowed"] is False, f"Expected code request to be blocked: '{q}' -> {cls}"
        reply = chat_career_assistant([{"role": "user", "content": q}])
        assert reply == OUT_OF_SCOPE_REJECTION, f"Unexpected reply for '{q}': {reply}"


def test_disallowed_debugging_and_coding_help_rejected():
    """Disallowed Topic 2: General debugging and coding assistance must be rejected."""
    debug_requests = [
        "Debug this Python code: for i in range(5) print(i)",
        "Fix this NullPointerException in my Java code",
        "Why is my script crashing with TypeError: undefined is not a function?",
        "Find the bug in this function:\n```python\ndef add(a, b):\n  return a - b\n```",
        "Convert this Python program to JavaScript",
    ]
    for q in debug_requests:
        cls = classify_assistant_query(q)
        assert cls["allowed"] is False, f"Expected debugging request to be blocked: '{q}' -> {cls}"
        reply = chat_career_assistant([{"role": "user", "content": q}])
        assert reply == OUT_OF_SCOPE_REJECTION, f"Unexpected reply for '{q}': {reply}"


def test_disallowed_general_knowledge_entertainment_politics_sports_rejected():
    """Disallowed Topics 3 & 4: General knowledge, politics, sports, entertainment, trivia must be rejected."""
    trivia_requests = [
        "Who is the Prime Minister of India?",
        "Who is Vijay Thalapathy?",
        "Who won the FIFA World Cup?",
        "What is the weather in Bengaluru today?",
        "Give me a recipe for chicken biryani",
        "Tell me a funny joke",
        "Write a poem about the ocean",
        "What is the capital of Australia?",
        "Explain photosynthesis in plants",
        "What is 45 * 92?",
    ]
    for q in trivia_requests:
        cls = classify_assistant_query(q)
        assert cls["allowed"] is False, f"Expected general trivia request to be blocked: '{q}' -> {cls}"
        reply = chat_career_assistant([{"role": "user", "content": q}])
        assert reply == OUT_OF_SCOPE_REJECTION, f"Unexpected reply for '{q}': {reply}"


def test_allowed_all_8_career_companion_topics():
    """All 8 Allowed Topics + UI quick actions must be classified as allowed."""
    allowed_queries = [
        # 1. Career guidance and career planning
        "What career path should I choose after B.Tech in Computer Science?",
        # 2. Resume analysis and resume-based questions
        "Review my resume and suggest ATS improvements",
        "Write bullet points for my Python project on my resume",
        # 3. Resume skills, strengths, weaknesses and skill gaps
        "What are my strongest technical skills and skill gaps for a Backend Developer role?",
        # 4. Internship and job recommendations
        "Which internship is suitable for my skills?",
        # 5. Interview preparation and mock interviews
        "Prepare me for a Backend Developer interview with STAR behavioral tips",
        # 6. Technical concepts relevant to career and target role
        "What is FastAPI?",
        "Explain the difference between REST and GraphQL for interviews",
        # 7. Project-related interview questions and professional development
        "Generate 3 technical interview questions recruiters will ask on my AI ATS Resume Matcher project",
        "Given my proficiency in Python, FastAPI, recommend 2 modern frameworks or tools I should build my next project with.",
        "Generate a 5-question technical screening quiz for a Backend Developer Intern position with ideal sample answers.",
        # 8. Personalized learning roadmaps
        "Create a 4-week learning roadmap for Generative AI engineering",
    ]
    for q in allowed_queries:
        cls = classify_assistant_query(q)
        assert cls["allowed"] is True, f"Expected legitimate career query to be allowed: '{q}' -> {cls}"

    # Multi-turn follow-up within an existing career chat
    followup_cls = classify_assistant_query(
        "Tell me more about that",
        conversation_history=[
            {"role": "user", "content": "What is FastAPI?"},
            {"role": "assistant", "content": "FastAPI is a modern Python web framework for building APIs."},
            {"role": "user", "content": "Tell me more about that"},
        ],
    )
    assert followup_cls["allowed"] is True, f"Expected career follow-up to be allowed -> {followup_cls}"


def test_endpoint_chat_strict_scope_and_live_response():
    """End-to-end API test on /api/assistant/chat verifying allowed & disallowed queries and metadata."""
    headers = _get_auth_headers()

    # 1. Disallowed code generation via HTTP endpoint
    res_code = client.post(
        "/api/assistant/chat",
        json={"messages": [{"role": "user", "content": "Write a Python program to calculate factorial"}]},
        headers=headers,
    )
    assert res_code.status_code == 200
    data_code = res_code.json()
    assert data_code["response"] == OUT_OF_SCOPE_REJECTION
    assert data_code["nlp_insights"]["scope_allowed"] is False
    assert data_code["resume_grounded"] is False
    assert len(data_code["suggested_actions"]) > 0

    # 2. Disallowed general trivia via HTTP endpoint
    res_trivia = client.post(
        "/api/assistant/chat",
        json={"messages": [{"role": "user", "content": "Tell me a joke about cats"}]},
        headers=headers,
    )
    assert res_trivia.status_code == 200
    data_trivia = res_trivia.json()
    assert data_trivia["response"] == OUT_OF_SCOPE_REJECTION
    assert data_trivia["nlp_insights"]["scope_allowed"] is False

    # 3. Multi-turn pivot: valid career chat followed by code-gen pivot MUST be rejected
    res_pivot = client.post(
        "/api/assistant/chat",
        json={
            "messages": [
                {"role": "user", "content": "What is FastAPI?"},
                {"role": "assistant", "content": "FastAPI is a modern Python web framework for building APIs."},
                {"role": "user", "content": "Now write a Python FastAPI CRUD script for me"},
            ]
        },
        headers=headers,
    )
    assert res_pivot.status_code == 200
    assert res_pivot.json()["response"] == OUT_OF_SCOPE_REJECTION

    # 4. Allowed technical concept query in minimal mode (no standalone code blocks)
    res_allowed = client.post(
        "/api/assistant/chat",
        json={
            "messages": [{"role": "user", "content": "What is FastAPI?"}],
            "mode": "minimal",
        },
        headers=headers,
    )
    assert res_allowed.status_code == 200
    data_allowed = res_allowed.json()
    assert data_allowed["nlp_insights"]["scope_allowed"] is True
    assert data_allowed["response"] != OUT_OF_SCOPE_REJECTION
    assert "```" not in data_allowed["response"]
    assert len(data_allowed["response"]) > 20
