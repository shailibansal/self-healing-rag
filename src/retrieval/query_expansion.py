import re

from ollama import chat


MODEL_NAME = "qwen2.5:3b"


def extract_queries(text):
    """
    Extract individual search queries from Qwen's response.
    """

    lines = text.splitlines()

    queries = []

    for line in lines:

        line = line.strip()

        # Remove numbering such as:
        # 1.
        # 2)
        # - 
        line = re.sub(
            r"^\s*(?:\d+[\.\)]|[-*])\s*",
            "",
            line
        )

        line = line.strip()

        if not line:
            continue

        # Ignore obvious explanations
        if len(line) < 5:
            continue

        queries.append(line)

    # Remove duplicates
    unique_queries = []

    for query in queries:

        if query.lower() not in [
            q.lower()
            for q in unique_queries
        ]:

            unique_queries.append(query)

    return unique_queries


def expand_query(question):
    """
    Generate multiple search queries from the
    original user question.
    """

    prompt = f"""
You are a query expansion component for a
government-policy Retrieval-Augmented Generation system.

The user asked:

{question}

Generate 4 alternative search queries that would help
retrieve the exact information needed to answer the question
from a government policy document.

Rules:

1. Keep the queries focused on the user's question.

2. Use important policy terms.

3. Do not answer the question.

4. Do not add facts that are not present in the question.

5. Each query should be short and suitable for semantic search.

6. Return ONLY the queries, one per line.

Example:

PMAY-U 2.0 eligibility criteria
PMAY-U 2.0 eligible beneficiaries
PMAY-U 2.0 eligibility requirements
PMAY-U 2.0 beneficiary conditions
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    result = response[
        "message"
    ][
        "content"
    ]

    queries = extract_queries(result)

    # Always retain the original question
    queries.insert(
        0,
        question
    )

    # Maximum 5 queries
    return queries[:5]