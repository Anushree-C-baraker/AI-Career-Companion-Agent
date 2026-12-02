from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.models.user import User
from app.utils.auth import get_current_user
from app.services.groq_service import evaluate_interview_answer

router = APIRouter(
    prefix="/api/interview",
    tags=["Interview Preparation & Strategies"]
)


class EvaluateAnswerRequest(BaseModel):
    role: str
    question: str
    answer: str


ROLE_QUESTIONS = {
    "Backend Developer": {
        "technical": [
            {
                "id": "be_1",
                "question": "What is the difference between synchronous and asynchronous request handling in FastAPI / Node.js, and when should you use AsyncIO?",
                "topic": "Architecture & Concurrency",
                "difficulty": "Medium",
                "model_answer": "Synchronous code executes sequentially, blocking the thread while waiting for I/O operations like database queries or external API calls. Asynchronous code uses an event loop and non-blocking I/O (async/await), allowing the server to handle thousands of concurrent requests while awaiting I/O without spawning extra threads. Use AsyncIO when your application is I/O-bound (REST calls, DB queries). For CPU-bound tasks (image processing, ML model inference), use multiprocessing or background worker queues like Celery or BullMQ."
            },
            {
                "id": "be_2",
                "question": "Explain database indexing in PostgreSQL / MySQL. How does a B-Tree index speed up queries, and what is the trade-off with write operations?",
                "topic": "Database Optimization",
                "difficulty": "Medium",
                "model_answer": "A B-Tree index maintains a self-balancing sorted tree structure pointing to row locations on disk. It reduces lookup time complexity from O(N) full-table scans to O(log N). The trade-off is write overhead: every INSERT, UPDATE, or DELETE requires rebalancing and updating the index structure, and indexes consume additional storage space. Indexes should be added on high-cardinality columns used in WHERE, JOIN, and ORDER BY clauses."
            },
            {
                "id": "be_3",
                "question": "How do you design a secure RESTful API with stateless authentication using JWT tokens?",
                "topic": "API Security",
                "difficulty": "Medium",
                "model_answer": "Stateless authentication with JWT involves signing a payload with a secret key or asymmetric RSA keypair. The client sends the token in the 'Authorization: Bearer <token>' header. Key security practices include: using HTTPS to prevent token sniffing, short expiration times (e.g. 15 minutes) coupled with refresh tokens, validating token signatures and claims on every protected route, storing tokens securely (HttpOnly SameSite cookies to mitigate XSS), and hashing passwords with bcrypt before DB storage."
            }
        ],
        "behavioral": [
            {
                "id": "be_beh_1",
                "question": "Tell me about a challenging bug you encountered in a project. How did you diagnose and resolve it?",
                "method": "STAR",
                "star_framework": {
                    "Situation": "Describe the project, feature, and unexpected behavior observed.",
                    "Task": "Explain your responsibility in isolating the root cause under time pressure.",
                    "Action": "Detail the debugging steps: checking logs, writing unit test reproducers, inspecting stack traces or SQL queries.",
                    "Result": "State the fix deployed, what tests verified it, and what monitoring or preventive steps you added."
                },
                "model_answer": "Situation: In our backend services project, our API started returning intermittent 500 errors during concurrent load testing.\nTask: As the backend engineer, I needed to identify the root cause, fix the failure, and ensure zero regressions before the release milestone.\nAction: I inspected centralized logs, reproduced the issue with a targeted pytest script, and discovered a race condition in database session pooling. I refactored the database dependency into scoped sessions with context managers.\nResult: The error rate dropped to 0%, API latency under 100 concurrent requests decreased by 35%, and I added regression test suites to CI/CD."
            },
            {
                "id": "be_beh_2",
                "question": "How do you handle receiving critical code review feedback on a pull request you worked hard on?",
                "method": "STAR",
                "star_framework": {
                    "Situation": "Mention a time a reviewer requested architectural changes or pointed out flaws.",
                    "Task": "Acknowledge the goal was producing the highest-quality codebase, not personal pride.",
                    "Action": "Explain how you asked clarifying questions, understood the rationale, and tested the suggestions.",
                    "Result": "Share the successful outcome: improved system performance or reliability and learning a new best practice."
                },
                "model_answer": "Situation: I submitted a pull request implementing a new indexing strategy, and a senior engineer pointed out that my approach would degrade write throughput.\nTask: My goal was to objectively evaluate their feedback and deliver the best solution for system reliability rather than defending my initial PR.\nAction: I set up benchmark tests comparing both approaches, scheduled a brief discussion to walk through the trade-offs, and refactored the PR to use partial indexes as recommended.\nResult: The refactored solution preserved query speed while preventing write performance degradation, and it established a reusable benchmarking pattern for our team."
            }
        ]
    },
    "Generative AI & LLM Engineer": {
        "technical": [
            {
                "id": "ai_1",
                "question": "What is Retrieval-Augmented Generation (RAG) and how does it prevent LLM hallucinations compared to fine-tuning?",
                "topic": "RAG & Vector Search",
                "difficulty": "Medium",
                "model_answer": "RAG couples an information retrieval system (vector database with embeddings) with an LLM. Instead of relying solely on the model's static pre-trained weights, RAG dynamically retrieves relevant chunks from an up-to-date knowledge base and injects them into the prompt as context. This minimizes hallucinations by grounding answers in factual source documents. Fine-tuning adjusts model weights for style, tone, or specific syntax, but is costly and less effective for dynamic factual retrieval."
            },
            {
                "id": "ai_2",
                "question": "How do vector embeddings work, and what distance metrics (Cosine vs Euclidean vs Dot Product) are used for similarity search?",
                "topic": "Vector Embeddings",
                "difficulty": "Hard",
                "model_answer": "Vector embeddings represent unstructured text as dense high-dimensional numerical vectors where semantic similarity corresponds to geometric proximity. Cosine similarity measures the angle between vectors (normalized for length, ideal for text of varying length). Euclidean distance (L2) measures straight-line distance (sensitive to vector magnitude). Dot product measures both angle and magnitude (fastest when vectors are already unit-normalized)."
            },
            {
                "id": "ai_3",
                "question": "How do you handle chunking strategies and prompt token context limits in production RAG architectures?",
                "topic": "LLM Context Management",
                "difficulty": "Medium",
                "model_answer": "Chunking strategies balance semantic coherence with token budgets. Fixed-size chunking with overlaps (e.g., 500 tokens with 50-token overlap) prevents losing context across boundaries. Sentence or semantic splitters split on markdown headings or paragraph breaks. To manage context windows, use re-ranking models (e.g., Cohere Re-ranker) to pass only the top 3-5 most relevant chunks into the LLM prompt, keeping latency low and avoiding context dilution."
            }
        ],
        "behavioral": [
            {
                "id": "ai_beh_1",
                "question": "How do you test and ensure ethical guardrails and safety when deploying generative AI features?",
                "method": "STAR",
                "star_framework": {
                    "Situation": "Working on an LLM application that interacts directly with users.",
                    "Task": "Ensure responses do not leak sensitive prompt instructions or output biased/hallucinated claims.",
                    "Action": "Implemented input validation guardrails, prompt security checks, and automated temperature/max-token boundaries.",
                    "Result": "Achieved zero safety violations and consistently accurate, grounded user interactions."
                },
                "model_answer": "Situation: During development of our automated AI Career Companion, we needed to ensure user queries could not induce prompt injection or output ungrounded advice.\nTask: My responsibility was to design an automated safety and validation layer before user requests reached the LLM.\nAction: I implemented input sanitization filters, wrapped system prompts with strict delimiter boundaries, and configured a second lightweight validation step to verify output compliance.\nResult: In automated stress testing with over 500 adversarial prompts, the pipeline successfully blocked 100% of injection attempts while preserving sub-second response latency."
            }
        ]
    },
    "Full Stack Developer": {
        "technical": [
            {
                "id": "fs_1",
                "question": "Explain the React reconciliation algorithm and how the Virtual DOM uses keys to optimize list rendering.",
                "topic": "Frontend Core",
                "difficulty": "Medium",
                "model_answer": "React maintains an in-memory Virtual DOM. When state changes, React creates a new VDOM tree and diffs it with the previous one (reconciliation). Keys provide a stable identity across renders, allowing React to quickly identify which items were added, removed, or reordered without re-rendering the entire list or resetting component state."
            },
            {
                "id": "fs_2",
                "question": "What are CORS (Cross-Origin Resource Sharing) errors, and how do you properly configure them on the server?",
                "topic": "Web Security & Networking",
                "difficulty": "Medium",
                "model_answer": "CORS is a browser security mechanism that blocks web pages from making requests to a different domain, port, or protocol than the one that served the page. To fix this, the backend server must respond to preflight OPTIONS requests with appropriate headers: 'Access-Control-Allow-Origin', 'Access-Control-Allow-Methods', and 'Access-Control-Allow-Headers'."
            },
            {
                "id": "fs_3",
                "question": "How do you manage global client-side state versus server-cache state in a modern full-stack web application?",
                "topic": "State Management Architecture",
                "difficulty": "Medium",
                "model_answer": "Modern full-stack architectures separate UI state (modals, dark mode, active tabs) from server cache (users, jobs, analytics). UI state is handled with React Context or lightweight stores like Zustand. Server state is managed using caching libraries (like React Query or SWR) that automatically handle background refetching, caching, deduplication, and optimistic updates without polluting global client state."
            }
        ],
        "behavioral": [
            {
                "id": "fs_beh_1",
                "question": "Describe a scenario where you had to quickly learn a new technology or framework to deliver a project milestone.",
                "method": "STAR",
                "star_framework": {
                    "Situation": "Project required integrating an unfamiliar library or framework under deadline.",
                    "Task": "Need to quickly build a reliable proof-of-concept and integrate it into the main app.",
                    "Action": "Reviewed official documentation, built a small standalone prototype, and read source examples.",
                    "Result": "Successfully delivered the feature on schedule with zero breaking changes."
                },
                "model_answer": "Situation: In our internship project, we needed to add real-time collaborative updates using WebSockets, a protocol I had not previously implemented in production.\nTask: I needed to learn the protocol, design the event contract, and integrate it with our React frontend within five days.\nAction: I studied the documentation, created an isolated proof-of-concept with a mock server, verified reconnection handling, and then integrated it into the production codebase.\nResult: The feature was deployed on time, reducing data polling overhead by 70% and providing users with instantaneous status updates."
            }
        ]
    },
    "Data Scientist / Analyst": {
        "technical": [
            {
                "id": "ds_1",
                "question": "What is the difference between Precision and Recall? When would you optimize for Recall over Precision?",
                "topic": "Machine Learning Metrics",
                "difficulty": "Medium",
                "model_answer": "Precision is True Positives / (True Positives + False Positives) — measuring how many predicted positive items were actually correct. Recall is True Positives / (True Positives + False Negatives) — measuring how many actual positive items were captured. Optimize for Recall when missing a positive case has severe consequences (e.g. cancer detection, fraud detection, safety monitoring)."
            },
            {
                "id": "ds_2",
                "question": "Explain how you handle skewed or missing data in a machine learning pipeline without introducing data leakage.",
                "topic": "Data Preprocessing",
                "difficulty": "Medium",
                "model_answer": "For missing values: impute using median/mode for numerical data or create a 'Missing' category for categoricals, or use KNN imputation. For skewed data: apply logarithmic or Box-Cox transformations. Crucially, all imputation and scaling parameters must be fitted ONLY on the training split and then applied to the validation/test split to prevent data leakage."
            }
        ],
        "behavioral": [
            {
                "id": "ds_beh_1",
                "question": "How do you communicate complex statistical findings or model predictions to non-technical business stakeholders?",
                "method": "STAR",
                "star_framework": {
                    "Situation": "Presenting data analysis results to managers with no math background.",
                    "Task": "Translate ROC-AUC and p-values into actionable business revenue or risk metrics.",
                    "Action": "Used visual charts, avoided technical jargon, and framed conclusions around business impact.",
                    "Result": "Stakeholders understood the recommendations and greenlit the proposed initiative."
                },
                "model_answer": "Situation: I completed a predictive churn analysis and needed to present the model recommendations to department managers who had no statistics background.\nTask: My objective was to translate statistical metrics (F1-score, feature importances) into concrete business risks and revenue preservation steps.\nAction: I visualized the findings into three customer cohorts using clean waterfall charts, avoided technical jargon, and framed the recommendations around customer retention ROI.\nResult: Management adopted the proposed outreach trigger, which decreased early customer drop-off by 18% in the subsequent quarter."
            }
        ]
    },
    "Frontend Developer": {
        "technical": [
            {
                "id": "fe_1",
                "question": "Explain the CSS Box Model and the difference between Flexbox and CSS Grid layout systems.",
                "topic": "CSS Architecture & Layout",
                "difficulty": "Easy",
                "model_answer": "The CSS box model consists of content, padding, border, and margin. Using 'box-sizing: border-box' ensures padding and borders are included within the specified width and height. Flexbox is a one-dimensional layout system ideal for distributing space along a single row or column (like toolbars and navigation bars). CSS Grid is a two-dimensional layout system designed for complex row-and-column grids (like dashboard layouts)."
            },
            {
                "id": "fe_2",
                "question": "What are Web Vitals (LCP, INP, CLS) and how do you optimize frontend rendering performance in React?",
                "topic": "Web Performance & Core Web Vitals",
                "difficulty": "Medium",
                "model_answer": "Core Web Vitals measure user experience: LCP (Largest Contentful Paint) measures loading speed, INP (Interaction to Next Paint) measures responsiveness, and CLS (Cumulative Layout Shift) measures visual stability. In React, optimize performance by code-splitting routes with React.lazy(), memoizing heavy components with React.memo/useMemo, optimizing image formats (WebP/AVIF) with explicit dimensions to avoid CLS, and avoiding synchronous layout thrashing."
            }
        ],
        "behavioral": [
            {
                "id": "fe_beh_1",
                "question": "How do you collaborate with designers when a proposed UI mockup is technically challenging or impacts performance?",
                "method": "STAR",
                "star_framework": {
                    "Situation": "A designer presented an animation-heavy layout that degraded frame rates on mobile devices.",
                    "Task": "Communicate technical constraints constructively while preserving the creative intent.",
                    "Action": "Profiled the prototype with Chrome DevTools, demonstrated where GPU paint lag occurred, and offered an optimized alternative using CSS transform animations.",
                    "Result": "The designer approved the modified approach, achieving 60fps animations across all tested devices."
                },
                "model_answer": "Situation: A design review included complex background blur filters and layered animations that caused noticeable jank on mid-range mobile devices.\nTask: I needed to address the performance degradation respectfully while preserving the visual polish the design team wanted.\nAction: I recorded DevTools performance traces showing frame drops, built a side-by-side prototype replacing filter-heavy effects with hardware-accelerated CSS transforms, and walked through both with the designer.\nResult: The team adopted the lightweight alternative, achieving smooth 60 FPS scrolling while retaining the visual aesthetic."
            }
        ]
    },
    "Cloud & DevOps Engineer": {
        "technical": [
            {
                "id": "ops_1",
                "question": "What is the difference between Docker containers and Virtual Machines, and how do multi-stage builds optimize images?",
                "topic": "Containerization & Docker",
                "difficulty": "Medium",
                "model_answer": "Virtual Machines virtualize the hardware and each run a full guest operating system on top of a hypervisor. Docker containers share the host OS kernel and run as isolated user-space processes, making them vastly lighter, faster to boot, and more resource-efficient. Multi-stage builds use multiple FROM directives in a single Dockerfile, allowing you to compile binaries in a build stage and copy only the final artifact into a minimal production runtime image (e.g. Alpine or distroless), reducing image size and attack surface."
            },
            {
                "id": "ops_2",
                "question": "Explain CI/CD pipeline automation and the difference between Blue-Green and Canary deployment strategies.",
                "topic": "CI/CD & Deployment",
                "difficulty": "Medium",
                "model_answer": "Continuous Integration automatically tests and builds code on every commit; Continuous Deployment automatically releases tested code to production. Blue-Green deployment runs two identical environments; new versions are deployed to the inactive environment (Green), tested, and router traffic is instantly switched. Canary deployment gradually routes a small percentage of user traffic (e.g. 5%) to the new release to monitor error rates and latency before rolling it out to 100% of users."
            }
        ],
        "behavioral": [
            {
                "id": "ops_beh_1",
                "question": "Describe how you handled a critical deployment failure or service outage.",
                "method": "STAR",
                "star_framework": {
                    "Situation": "A newly deployed service version caused traffic timeouts or crash-looping pods.",
                    "Task": "Restore service availability immediately and conduct a blameless post-mortem.",
                    "Action": "Triggered an automated rollback to the previous stable release, analyzed Kubernetes logs, and fixed the configuration error in staging.",
                    "Result": "Restored 100% uptime within three minutes and added automated health check probes to prevent recurring issues."
                },
                "model_answer": "Situation: After a scheduled deployment, a microservice entered a CrashLoopBackOff state due to an unexpected environment variable mismatch.\nTask: My top priority was minimizing downtime for active users and isolating the root cause.\nAction: I immediately rolled back to the previous stable image tag via kubectl, restored healthy traffic within 90 seconds, and then reproduced the missing environment variable in our staging environment.\nResult: Service availability was restored quickly, and I updated our Helm charts and CI pipeline with strict schema validation to prevent misconfigured deployments from reaching production."
            }
        ]
    }
}

ROLE_STRATEGIES = {
    "Backend Developer": {
        "preparation_checklist": [
            "Review time & space complexity (Big-O) for array, hashmap, and tree operations.",
            "Be ready to write clean, modular REST endpoints with schema validation.",
            "Prepare to explain relational database design, indexing, and foreign keys.",
            "Understand HTTP status codes (200, 201, 400, 401, 403, 404, 500)."
        ],
        "interview_dos": [
            "Do think out loud while writing code or designing schemas.",
            "Do ask about input constraints and edge cases (null inputs, huge datasets).",
            "Do mention unit testing and error handling before the interviewer prompts you."
        ],
        "interview_donts": [
            "Don't jump straight into code without clarifying requirements.",
            "Don't ignore database query optimization or perform N+1 queries."
        ],
        "questions_to_ask_interviewer": [
            "What does the deployment and CI/CD workflow look like for interns on your team?",
            "How does your engineering team approach code reviews and architectural decisions?",
            "What is an example of an impactful project past interns have shipped?"
        ]
    },
    "Generative AI & LLM Engineer": {
        "preparation_checklist": [
            "Be crystal clear on RAG pipelines (chunking, embedding models, vector indexing).",
            "Understand prompt engineering strategies (few-shot, chain-of-thought, system prompts).",
            "Know how to benchmark and evaluate model latency vs accuracy trade-offs.",
            "Understand safety guardrails, prompt injection risks, and grounding."
        ],
        "interview_dos": [
            "Do emphasize hallucination prevention and citation tracking.",
            "Do discuss cost optimization (token efficiency, context window management).",
            "Do articulate trade-offs between open-source models and managed API endpoints."
        ],
        "interview_donts": [
            "Don't claim fine-tuning is always superior to RAG for knowledge updates.",
            "Don't treat LLMs as black boxes without considering safety and validation."
        ],
        "questions_to_ask_interviewer": [
            "What LLM architectures and vector databases are currently in your production stack?",
            "How does your team evaluate accuracy and safety in real-world user queries?"
        ]
    },
    "Full Stack Developer": {
        "preparation_checklist": [
            "Master React component lifecycle, custom hooks, and state management.",
            "Understand asynchronous JavaScript, Promises, and async/await.",
            "Review responsive layouts, CSS flexbox/grid, and browser performance.",
            "Be prepared to design RESTful contracts between client and server."
        ],
        "interview_dos": [
            "Do build clean, reusable UI components with responsive design.",
            "Do demonstrate how frontend state connects cleanly to backend REST endpoints.",
            "Do explain optimistic UI updates and error boundary handling."
        ],
        "interview_donts": [
            "Don't neglect loading and error states in user interfaces.",
            "Don't hardcode API URLs or secrets in frontend repositories."
        ],
        "questions_to_ask_interviewer": [
            "How do your frontend and backend engineers collaborate during sprint cycles?",
            "What design system or component library does your team utilize?"
        ]
    },
    "Data Scientist / Analyst": {
        "preparation_checklist": [
            "Review core probability, hypothesis testing, p-values, and confidence intervals.",
            "Be ready to explain evaluation metrics: Precision, Recall, F1, ROC-AUC.",
            "Prepare to write efficient SQL aggregations, window functions, and joins.",
            "Understand data preprocessing, missing value imputation, and avoiding data leakage."
        ],
        "interview_dos": [
            "Do tie model metrics back to business KPIs and operational impact.",
            "Do explain validation strategy (k-fold cross validation, time-based splits).",
            "Do discuss feature engineering and handling class imbalances."
        ],
        "interview_donts": [
            "Don't fit scalers or imputers before splitting training and test sets.",
            "Don't rely solely on accuracy for imbalanced classification tasks."
        ],
        "questions_to_ask_interviewer": [
            "How are machine learning models deployed and monitored in your production pipelines?",
            "What data infrastructure and warehouse tools (Snowflake, BigQuery) does your team use?"
        ]
    },
    "Frontend Developer": {
        "preparation_checklist": [
            "Master HTML semantics, accessible ARIA attributes, and keyboard navigation.",
            "Review CSS specificity, Box Model, Flexbox, and CSS Grid.",
            "Understand JavaScript event loop, closures, prototypes, and asynchronous execution.",
            "Know Core Web Vitals (LCP, INP, CLS) and frontend optimization techniques."
        ],
        "interview_dos": [
            "Do demonstrate strong attention to responsive design and mobile ergonomics.",
            "Do talk about accessibility (a11y) and keyboard navigation standards.",
            "Do discuss state management trade-offs and component composition."
        ],
        "interview_donts": [
            "Don't ignore cross-browser compatibility or accessibility.",
            "Don't trigger unnecessary re-renders in performance-sensitive lists."
        ],
        "questions_to_ask_interviewer": [
            "How does your team ensure accessibility and responsive quality in design handoffs?",
            "What frontend tooling and automated testing (Playwright, Jest) do you rely on?"
        ]
    },
    "Cloud & DevOps Engineer": {
        "preparation_checklist": [
            "Review Linux administration, shell scripting, process management, and networking.",
            "Understand Docker containerization, multi-stage builds, and layer caching.",
            "Master CI/CD pipeline automation, test gates, and artifact publishing.",
            "Understand cloud infrastructure basics (VPCs, subnets, IAM roles, security groups)."
        ],
        "interview_dos": [
            "Do emphasize Infrastructure as Code (IaC) and reproducibility.",
            "Do explain health check probes, zero-downtime deployments, and rollbacks.",
            "Do prioritize security best practices like least-privilege IAM and secret scanning."
        ],
        "interview_donts": [
            "Don't bake secrets or credentials into Docker images.",
            "Don't deploy manual changes directly to production servers."
        ],
        "questions_to_ask_interviewer": [
            "What cloud providers (AWS, GCP, Azure) and orchestration tools does your team use?",
            "How do you handle automated rollbacks and incident response alerting?"
        ]
    }
}


@router.get("/roles")
def get_available_roles():
    return list(ROLE_QUESTIONS.keys())


@router.get("/questions")
def get_interview_questions(role: Optional[str] = "Backend Developer"):
    selected_role = role if role in ROLE_QUESTIONS else "Backend Developer"
    return {
        "role": selected_role,
        "technical_questions": ROLE_QUESTIONS[selected_role]["technical"],
        "behavioral_questions": ROLE_QUESTIONS[selected_role]["behavioral"]
    }


@router.get("/strategies")
def get_interview_strategies(role: Optional[str] = "Backend Developer"):
    selected_role = role if role in ROLE_STRATEGIES else "Backend Developer"
    return {
        "role": selected_role,
        "strategy": ROLE_STRATEGIES[selected_role]
    }


@router.post("/evaluate-answer")
def evaluate_mock_answer(
    payload: EvaluateAnswerRequest,
    current_user: User = Depends(get_current_user)
):
    if not payload.answer.strip():
        raise HTTPException(status_code=400, detail="Answer cannot be empty")

    evaluation = evaluate_interview_answer(
        role=payload.role,
        question=payload.question,
        answer=payload.answer
    )

    return evaluation
