# 🤖 DecodeLabs AI — Project 3: AI Recommendation Logic

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-TF--IDF%20%2B%20Cosine%20Similarity-7c6af7?style=for-the-badge)
![Type](https://img.shields.io/badge/Type-Content--Based%20Filtering-f9a03f?style=for-the-badge)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-FF6F00?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-00E5A0?style=for-the-badge)

**A content-based career path recommender powered by TF-IDF vectorization and cosine similarity — Part of the DecodeLabs Industrial AI Training Program.**

</div>

---

## 📌 Project Overview

This is **Project 3** of the DecodeLabs AI internship series, introducing **Recommendation Systems** — the AI behind Netflix, Spotify, and LinkedIn's "People you may know."

The engine uses **Content-Based Filtering**: it matches a user's skill profile against 10 job role profiles using mathematical vector similarity. No user-history data is needed — the content (skills) itself drives the logic.

> _"The algorithm doesn't guess — it measures. Every skill you add is a dimension in vector space."_

---

## ✨ Features

| Feature                  | Description                                                |
| ------------------------ | ---------------------------------------------------------- |
| 🧮 TF-IDF Vectorization  | Converts skill lists into weighted numerical vectors       |
| 📐 Cosine Similarity     | Measures angular alignment between user and role vectors   |
| 🎯 Top-3 Recommendations | Ranked career paths with match percentage                  |
| 📚 Gap Analysis          | Shows matching skills and skills to learn next             |
| 📊 Full Ranking          | All 10 roles scored and displayed transparently            |
| 🖥️ Rich GUI              | Two-panel dark app with quick-add chips and explainer tab  |
| 📦 Modular Design        | `recommender.py` is a clean importable module              |
| 🛡️ Cold Start Handled    | Unknown skills accepted with a warning; minimum 3 required |

---

## 🗂️ Project Structure

```
project-3-recommender/
│
├── recommender.py      # Core engine — TF-IDF, cosine similarity, ranking API
├── gui_p3.py           # Two-panel GUI — imports recommender.py
├── README.md           # This file
└── images/
      ├── topMatches.png    # Top Matches tab — ranked recommendation cards
      ├── FullRanking.png   # Full Ranking tab — all 10 roles with score bars
      └── howItWorks        # How It Works tab — algorithm explanation
```

---

## ⚙️ How It Works

### The IPO Pipeline

```
PHASE 1 — INPUT
  Build vocabulary: 83 unique skills across 10 job roles
      ↓
  Compute IDF weights: penalise common skills (e.g. "python")
      ↓
  Collect user skills (minimum 3) via survey or GUI

PHASE 2 — PROCESS
  TF-IDF vectorize user skill list → user_vector [83 dims]
      ↓
  TF-IDF vectorize each job role   → role_vector [83 dims]
      ↓
  Cosine similarity: cos(θ) = (A·B) / (‖A‖ × ‖B‖) for each role
      ↓
  Sort by score descending → Top-3 extracted

PHASE 3 — OUTPUT
  Ranked cards: match %, description, tools, salary
  Matching skills (✅) and learning gap (📚)
  Full ranking of all 10 roles for transparency
```

### TF-IDF Explained

**Term Frequency (TF)** = occurrences of skill ÷ total skills in profile

**Inverse Document Frequency (IDF)** = `log(N / (1 + df)) + 1`

- N = total job roles (10)
- df = number of roles containing that skill
- Common skills like `python` (appears in 7 roles) get a low IDF weight
- Rare skills like `bert` or `kafka` get a high IDF weight — they're more distinguishing

**TF-IDF** = `TF × IDF` → a high score means a skill is frequent _in your profile_ but rare _across roles_

### Cosine Similarity Explained

```
cos(θ) = (A · B) / (‖A‖ × ‖B‖)

A · B  = dot product  (sum of element-wise products)
‖A‖   = magnitude of user vector
‖B‖   = magnitude of role vector

Score 1.0 → perfectly aligned skill profiles
Score 0.0 → zero overlap (orthogonal vectors)
```

Cosine similarity is **magnitude-invariant**: a profile with 3 skills and one with 15 skills that cover the same _topics_ will score equally. Only the _direction_ (topic focus) matters — not the length.

---

## 📦 Dependencies

```bash
# No external packages needed — uses Python stdlib only
python --version  # 3.10+
```

| Module                | Purpose                             |
| --------------------- | ----------------------------------- |
| `math`                | `sqrt`, `log` for TF-IDF and cosine |
| `collections.Counter` | Term frequency counting             |
| `tkinter`             | GUI framework (bundled with Python) |

---

## 🚀 Getting Started

### ▶️ Run CLI Mode

```bash
python recommender.py
```

**Sample session:**

```
  Engine ready — 83 skills, 10 roles

  Skill #1: python
  ✓ python
  Skill #2: machine learning
  ✓ machine learning
  Skill #3: tensorflow
  ✓ tensorflow
  Skill #4: pytorch
  ✓ pytorch
  Skill #5: done

  #1 Machine Learning Engineer  —  51.4%
     Builds and deploys production-grade ML models.
     Salary: $115,000 – $165,000
     ✅ machine learning, pytorch, python, tensorflow

  #2 AI/NLP Engineer  —  47.5%
     ...
```

### 🎨 Run GUI Mode

```bash
python gui_p3.py
```

The GUI opens immediately with a two-panel layout:

- **Left panel** — skill entry, quick-add chips, skill tag manager
- **Right panel** — three tabs: Top Matches, Full Ranking, How It Works

---

## 📸 Screenshots

### Top Matches Tab

> _Ranked recommendation cards with score bars, matching skills, and learning gaps_

![Top Matches](images\topMatches.png)

### Full Ranking Tab

> _All 10 roles scored and visualised with horizontal score bars_

![Full Ranking](images\FullRanking.png)

### How It Works Tab

> _In-app algorithm explainer covering TF-IDF, cosine similarity, and cold start_

![Explainer](images/howItWorks.png)

---

## 🔌 Using `recommender.py` as a Module

```python
from recommender import rank_job_roles, build_vocabulary, JOB_ROLES

# One-call API — returns full sorted list
results = rank_job_roles(["python", "machine learning", "pytorch", "deep learning"])

for role_name, score, role_data, matching, missing in results[:3]:
    print(f"{role_name}: {score*100:.1f}%")
    print(f"  Matching: {matching}")
    print(f"  To learn: {missing[:3]}")

# Output:
# Machine Learning Engineer: 51.4%
#   Matching: ['deep learning', 'machine learning', 'python', 'pytorch']
#   To learn: ['api development', 'cloud computing', 'data pipelines']
```

### Module API Reference

| Function                          | Returns       | Description              |
| --------------------------------- | ------------- | ------------------------ |
| `build_vocabulary(job_roles?)`    | `list[str]`   | 83 unique skills, sorted |
| `sanitize_skills(raw)`            | `list[str]`   | Lowercase + strip        |
| `compute_tf(skill_list)`          | `dict`        | Term frequency scores    |
| `compute_idf(job_roles?, vocab?)` | `dict`        | IDF weights per term     |
| `vectorize(skills, vocab, idf)`   | `list[float]` | TF-IDF vector (83 dims)  |
| `cosine_similarity(vec_a, vec_b)` | `float`       | 0.0 – 1.0 score          |
| `rank_job_roles(skills, ...)`     | `list[tuple]` | Full sorted results      |

Each result tuple: `(role_name, score, role_data, matching_skills, missing_skills)`

---

## 📊 Knowledge Base

10 job roles, 83 unique skills across 5 domains:

| Domain        | Roles                                                       |
| ------------- | ----------------------------------------------------------- |
| AI / ML       | Data Scientist, Machine Learning Engineer, AI/NLP Engineer  |
| Data          | Data Engineer                                               |
| Web           | Frontend Developer, Full Stack Developer, Backend Developer |
| Cloud / Infra | DevOps Engineer, Cloud Architect                            |
| Security      | Cybersecurity Analyst                                       |

---

## 📚 Concepts Demonstrated

- **Content-Based Filtering** — recommending by matching feature profiles, not user history
- **TF-IDF Vectorization** — converting text to weighted numerical vectors
- **Cosine Similarity** — measuring angular alignment in high-dimensional space
- **Vector Space Model** — skills as dimensions, profiles as points in 83-D space
- **Cold Start Bypass** — minimum skill requirement + vocabulary validation
- **Explainability** — showing why a recommendation was made (matching/missing skills)
- **IDF Weighting** — suppressing generic skills, surfacing distinguishing ones
- **Modular Design** — engine as importable module, GUI as separate layer

---

## 🏷️ Tech Stack

- **Language:** Python 3.10+ (stdlib only — no pip installs)
- **Math:** `math.log`, `math.sqrt` — TF-IDF + cosine from scratch
- **GUI:** Tkinter + ttk (bundled with Python)
- **Algorithm:** Content-Based Filtering
- **Vectorization:** TF-IDF (hand-coded)
- **Similarity:** Cosine Similarity (hand-coded)
