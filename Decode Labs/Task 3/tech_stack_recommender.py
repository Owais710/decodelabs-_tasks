import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "raw_skills.csv"
TOP_N = 3
MIN_SKILLS = 3


def load_job_roles(path: str) -> pd.DataFrame:
    """Load the job-role -> skills dataset."""
    df = pd.read_csv(path)
    # "Python;SQL;ML" -> "Python SQL ML" so TfidfVectorizer treats each
    # skill as a separate token instead of one long semicolon-joined string.
    df["skills_text"] = df["skills"].str.replace(";", " ")
    return df


def get_user_skills() -> list:
    """
    Step 1 - Ingestion.
    Collect at least MIN_SKILLS skills from the user (comma-separated).
    """
    print(f"Enter at least {MIN_SKILLS} skills, separated by commas.")
    print("Example: Python, Cloud, Automation\n")
    while True:
        raw = input("Your skills: ")
        skills = [s.strip() for s in raw.split(",") if s.strip()]
        if len(skills) >= MIN_SKILLS:
            return skills
        print(f"Please enter at least {MIN_SKILLS} skills.")


def recommend(user_skills: list, jobs_df: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Steps 2-4 - Scoring, Sorting, Filtering."""
    # Build the shared vocabulary space from the job dataset ONLY, then
    # reuse that exact vocabulary to encode the user's skills. This mirrors
    # the briefing's warning: item features and user features must map to
    # the same vocabulary, or the similarity math silently breaks (a skill
    # typed by the user that never appears in the dataset just contributes
    # zero — it can't match anything).
    corpus = jobs_df["skills_text"].tolist()
    user_doc = " ".join(user_skills)

    vectorizer = TfidfVectorizer()
    job_vectors = vectorizer.fit_transform(corpus)     # fit on job docs
    user_vector = vectorizer.transform([user_doc])      # reuse same vocabulary

    # Step 2: Scoring — cosine similarity between user vector and every job
    scores = cosine_similarity(user_vector, job_vectors).flatten()

    results = jobs_df.copy()
    results["match_score"] = scores

    # Step 3 + 4: Sorting (descending) then Filtering (Top-N)
    top_matches = results.sort_values("match_score", ascending=False).head(top_n)
    return top_matches[["role", "skills", "match_score"]]


def print_results(matches: pd.DataFrame):
    print("\nTop career path matches for you:\n")
    for _, row in matches.iterrows():
        pct = row["match_score"] * 100
        print(f"- {row['role']} ({pct:.1f}% match)")
        print(f"    requires: {row['skills'].replace(';', ', ')}")


def main():
    jobs_df = load_job_roles(DATA_PATH)

    # Allow non-interactive testing: python tech_stack_recommender.py Python,SQL,Cloud
    if len(sys.argv) > 1:
        user_skills = [s.strip() for s in sys.argv[1].split(",") if s.strip()]
    else:
        user_skills = get_user_skills()

    top_matches = recommend(user_skills, jobs_df)
    print_results(top_matches)


if __name__ == "__main__":
    main()
