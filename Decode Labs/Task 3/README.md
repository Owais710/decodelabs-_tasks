# Project 3: AI Recommendation Logic

## Tech Stack Recommender 

Content-based filtering using TF-IDF vectors + cosine similarity — the
deck's own more advanced follow-on assignment, mapping a user's skills to
the closest-matching job roles.

**How it works (4-step pipeline):**
1. **Ingestion** — collect at least 3 user skills.
2. **Scoring** — `TfidfVectorizer` turns both job-role skill lists and the
   user's skills into weighted vectors *in the same vocabulary space*
   (fit on the job dataset, then `.transform()` — not `.fit_transform()` —
   on the user's input, so both sides map to identical vocabulary).
   `cosine_similarity` then scores the user against every job role.
3. **Sorting** — rank job roles by similarity score, descending.
4. **Filtering** — keep only the top 3, to avoid choice overload.

**Example output:**
```
Input: Security, Networking, Linux
1. Cybersecurity Analyst     (67.7% match)
2. Cloud Architect           (47.7% match)
3. Database Administrator    (40.7% match)
```

