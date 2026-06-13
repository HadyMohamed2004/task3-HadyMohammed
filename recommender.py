# ============================================================
#  DecodeLabs — AI Industrial Training | Batch 2026
#  Project 3: AI Recommendation Logic  (MODULE)
#  Engine:    Content-Based Filtering
#  Math:      TF-IDF Vectorization + Cosine Similarity
# ============================================================

import math
from collections import Counter

JOB_ROLES = {
    "Data Scientist": {
        "skills": [
            "python", "machine learning", "sql", "statistics",
            "data analysis", "pandas", "numpy", "scikit-learn",
            "data visualization", "deep learning", "tensorflow",
            "jupyter", "r", "probability", "feature engineering"
        ],
        "description": "Extracts insights from large datasets using statistical modeling and ML.",
        "tools":       "Python, SQL, TensorFlow, Pandas, Jupyter",
        "avg_salary":  "$95,000 – $140,000"
    },
    "Machine Learning Engineer": {
        "skills": [
            "python", "machine learning", "deep learning", "tensorflow",
            "pytorch", "mlops", "docker", "kubernetes", "api development",
            "model deployment", "scikit-learn", "numpy", "cloud computing",
            "data pipelines", "feature engineering", "neural networks"
        ],
        "description": "Builds and deploys production-grade ML models and infrastructure.",
        "tools":       "Python, PyTorch, Docker, Kubernetes, AWS",
        "avg_salary":  "$115,000 – $165,000"
    },
    "Backend Developer": {
        "skills": [
            "python", "java", "sql", "api development", "databases",
            "rest api", "nodejs", "docker", "git", "linux",
            "microservices", "postgresql", "mongodb", "system design",
            "data structures", "algorithms"
        ],
        "description": "Designs and builds server-side logic, databases, and APIs.",
        "tools":       "Python/Java, SQL, Docker, REST APIs, Git",
        "avg_salary":  "$85,000 – $130,000"
    },
    "DevOps Engineer": {
        "skills": [
            "docker", "kubernetes", "aws", "cloud computing", "linux",
            "ci/cd", "git", "automation", "terraform", "ansible",
            "monitoring", "bash scripting", "infrastructure", "networking",
            "security", "jenkins"
        ],
        "description": "Automates infrastructure and deployment pipelines for rapid delivery.",
        "tools":       "Docker, Kubernetes, AWS, Terraform, Jenkins",
        "avg_salary":  "$100,000 – $150,000"
    },
    "Cloud Architect": {
        "skills": [
            "aws", "cloud computing", "azure", "google cloud", "networking",
            "security", "infrastructure", "terraform", "docker",
            "kubernetes", "system design", "microservices", "cost optimization",
            "automation", "linux"
        ],
        "description": "Designs scalable cloud infrastructure for enterprise systems.",
        "tools":       "AWS, Azure, GCP, Terraform, Kubernetes",
        "avg_salary":  "$130,000 – $185,000"
    },
    "Data Engineer": {
        "skills": [
            "python", "sql", "data pipelines", "apache spark", "hadoop",
            "airflow", "databases", "postgresql", "mongodb", "aws",
            "etl", "data warehousing", "kafka", "cloud computing",
            "pandas", "linux"
        ],
        "description": "Builds and maintains pipelines that collect, store, and transform data.",
        "tools":       "Python, Spark, Airflow, SQL, AWS",
        "avg_salary":  "$95,000 – $140,000"
    },
    "Frontend Developer": {
        "skills": [
            "javascript", "html", "css", "react", "vue",
            "typescript", "ui/ux design", "api development", "git",
            "rest api", "nodejs", "web design", "responsive design",
            "performance optimization", "testing"
        ],
        "description": "Builds user-facing interfaces and web experiences.",
        "tools":       "JavaScript, React, HTML/CSS, TypeScript, Git",
        "avg_salary":  "$80,000 – $125,000"
    },
    "Cybersecurity Analyst": {
        "skills": [
            "security", "networking", "linux", "python", "penetration testing",
            "ethical hacking", "firewalls", "encryption", "siem",
            "vulnerability assessment", "incident response", "bash scripting",
            "cloud computing", "compliance", "risk management"
        ],
        "description": "Protects systems and networks from digital threats and breaches.",
        "tools":       "Kali Linux, Wireshark, Metasploit, Python, SIEM",
        "avg_salary":  "$85,000 – $135,000"
    },
    "AI/NLP Engineer": {
        "skills": [
            "python", "natural language processing", "deep learning", "tensorflow",
            "pytorch", "transformers", "bert", "machine learning",
            "text processing", "neural networks", "hugging face",
            "data analysis", "api development", "research", "mathematics"
        ],
        "description": "Builds AI systems that understand and generate human language.",
        "tools":       "Python, HuggingFace, PyTorch, Transformers, NLP",
        "avg_salary":  "$120,000 – $175,000"
    },
    "Full Stack Developer": {
        "skills": [
            "javascript", "python", "react", "nodejs", "sql",
            "html", "css", "api development", "docker", "git",
            "databases", "rest api", "typescript", "mongodb",
            "system design", "testing"
        ],
        "description": "Develops both client-side and server-side of web applications.",
        "tools":       "JavaScript, Python, React, Node.js, Docker",
        "avg_salary":  "$90,000 – $140,000"
    }
}


def build_vocabulary(job_roles=None):
    if job_roles is None:
        job_roles = JOB_ROLES
    vocab = set()
    for role_data in job_roles.values():
        for skill in role_data["skills"]:
            vocab.add(skill.lower().strip())
    return sorted(list(vocab))


def sanitize_skills(raw_skills):
    return [s.lower().strip() for s in raw_skills if s.strip()]


def compute_tf(skill_list):
    total  = len(skill_list)
    counts = Counter(skill_list)
    return {skill: count / total for skill, count in counts.items()}


def compute_idf(job_roles=None, vocabulary=None):
    if job_roles  is None: job_roles  = JOB_ROLES
    if vocabulary is None: vocabulary = build_vocabulary(job_roles)
    total_docs = len(job_roles)
    idf_scores = {}
    for term in vocabulary:
        doc_count = sum(
            1 for role_data in job_roles.values()
            if term in [s.lower() for s in role_data["skills"]]
        )
        idf_scores[term] = math.log(total_docs / (1 + doc_count)) + 1
    return idf_scores


def vectorize(skill_list, vocabulary, idf_scores):
    tf_scores = compute_tf(skill_list)
    return [tf_scores.get(term, 0.0) * idf_scores.get(term, 1.0)
            for term in vocabulary]


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a ** 2 for a in vec_a))
    mag_b = math.sqrt(sum(b ** 2 for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def rank_job_roles(user_skills, vocabulary=None, idf_scores=None, job_roles=None, top_n=None):
    """
    Main public API.
    Returns full sorted list of:
      (role_name, score_float, role_data_dict, matching_skills_list, missing_skills_list)
    Caller slices to top_n if needed.
    """
    if job_roles  is None: job_roles  = JOB_ROLES
    if vocabulary is None: vocabulary = build_vocabulary(job_roles)
    if idf_scores is None: idf_scores = compute_idf(job_roles, vocabulary)

    clean        = sanitize_skills(user_skills)
    user_vector  = vectorize(clean if clean else ["__empty__"], vocabulary, idf_scores)

    scored = []
    for role_name, role_data in job_roles.items():
        role_vector = vectorize(role_data["skills"], vocabulary, idf_scores)
        score       = cosine_similarity(user_vector, role_vector)
        role_set    = set(s.lower() for s in role_data["skills"])
        user_set    = set(clean)
        scored.append((role_name, score, role_data,
                       sorted(role_set & user_set),
                       sorted(role_set - user_set)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored if top_n is None else scored[:top_n]


def run_recommender():
    vocabulary = build_vocabulary()
    idf_scores = compute_idf()
    print(f"\n  Engine ready — {len(vocabulary)} skills, {len(JOB_ROLES)} roles")
    while True:
        print("\n" + "=" * 60)
        collected = []
        while True:
            raw = input(f"  Skill #{len(collected)+1}: ").strip()
            if raw.lower() in ('done', 'q', 'exit'):
                if len(collected) >= 3:
                    break
                print("  Need at least 3 skills.")
                continue
            if not raw:
                continue
            skill = raw.lower().strip()
            if skill not in vocabulary:
                print(f"  Warning: '{skill}' not in DB — adds no score.")
            collected.append(skill)
            print(f"  ✓ {skill}")
            if len(collected) >= 3:
                print("  Type more or 'done'.")

        results = rank_job_roles(collected, vocabulary, idf_scores)
        for rank, (name, score, data, matching, missing) in enumerate(results[:3], 1):
            print(f"\n  #{rank} {name}  —  {score*100:.1f}%")
            print(f"     {data['description']}")
            print(f"     Salary: {data['avg_salary']}")
            if matching: print(f"     ✅ {', '.join(matching)}")
            if missing:  print(f"     📚 {', '.join(missing[:3])}")

        if input("\n  Try again? (y/n): ").strip().lower() != 'y':
            print("  Done!")
            break


if __name__ == "__main__":
    run_recommender()