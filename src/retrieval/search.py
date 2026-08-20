import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_DIR = "chroma_db"

COLLECTION_NAME = "government_policies"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

client = chromadb.PersistentClient(
    path=CHROMA_DIR
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# ============================================================
# QUERY EXPANSION
# ============================================================

def expand_query(query):
    """
    Generate several search queries related to the
    original question.

    This improves recall by searching for the same
    information using different wording.
    """

    query_lower = query.lower()

    queries = [
        query
    ]

    # --------------------------------------------------------
    # PMAY-U 2.0 eligibility
    # --------------------------------------------------------

    if (
        "eligib" in query_lower
        or "eligible" in query_lower
        or "criteria" in query_lower
        or "who" in query_lower
    ):

        queries.extend([
            "Who is eligible for PMAY-U 2.0?",
            "PMAY-U 2.0 beneficiaries",
            "eligibility for PMAY-U 2.0",
            "PMAY-U 2.0 eligibility details",
            "conditions for PMAY-U 2.0 beneficiaries",
            "PMAY-U 2.0 eligibility criteria EWS LIG MIG",
            "PMAY-U 2.0 no pucca house eligibility",
            "PMAY-U 2.0 previous housing scheme eligibility"
        ])


    # --------------------------------------------------------
    # Income-related questions
    # --------------------------------------------------------

    if (
        "income" in query_lower
        or "ews" in query_lower
        or "lig" in query_lower
        or "mig" in query_lower
    ):

        queries.extend([
            "PMAY-U 2.0 EWS income limit",
            "PMAY-U 2.0 LIG income limit",
            "PMAY-U 2.0 MIG income limit",
            "PMAY-U 2.0 annual income criteria",
            "PMAY-U 2.0 income ₹3 lakh ₹6 lakh ₹9 lakh"
        ])


    # --------------------------------------------------------
    # Remove duplicate queries
    # --------------------------------------------------------

    unique_queries = []

    for q in queries:

        if q not in unique_queries:
            unique_queries.append(q)

    return unique_queries


# ============================================================
# IMPORTANT TERM BOOSTING
# ============================================================

def calculate_keyword_boost(
    text,
    query
):
    """
    Give additional score to documents containing
    important terms.

    This helps retrieve the actual eligibility section
    instead of unrelated chunks from the same page.
    """

    text_lower = text.lower()

    query_lower = query.lower()

    boost = 0.0


    # --------------------------------------------------------
    # General eligibility terms
    # --------------------------------------------------------

    eligibility_terms = [
        "eligibility criteria",
        "eligible",
        "beneficiaries",
        "ews",
        "lig",
        "mig",
        "pucca house",
        "annual income",
        "income criteria",
        "income"
    ]

    for term in eligibility_terms:

        if term in text_lower:
            boost += 0.05


    # --------------------------------------------------------
    # Very important PMAY eligibility phrases
    # --------------------------------------------------------

    important_phrases = [
        "no pucca house",
        "anywhere in the country",
        "annual income",
        "up to ₹3 lakh",
        "₹3 lakh up to ₹6 lakh",
        "₹6 lakh up to ₹9 lakh",
        "ews households",
        "lig is defined",
        "mig is defined",
        "last 20 years"
    ]

    for phrase in important_phrases:

        if phrase in text_lower:
            boost += 0.15


    # --------------------------------------------------------
    # Query-specific boosting
    # --------------------------------------------------------

    if "income" in query_lower:

        income_terms = [
            "annual income",
            "₹3 lakh",
            "₹6 lakh",
            "₹9 lakh",
            "ews",
            "lig",
            "mig"
        ]

        for term in income_terms:

            if term in text_lower:
                boost += 0.12


    if (
        "eligib" in query_lower
        or "criteria" in query_lower
        or "who" in query_lower
    ):

        criteria_terms = [
            "eligibility criteria",
            "no pucca house",
            "ews",
            "lig",
            "mig",
            "last 20 years",
            "eligible"
        ]

        for term in criteria_terms:

            if term in text_lower:
                boost += 0.10


    return boost


# ============================================================
# SEARCH
# ============================================================

def search(
    query,
    top_k=5
):
    """
    Perform multi-query retrieval and re-rank results.

    Returns a list of dictionaries:

    [
        {
            "text": "...",
            "source": "...",
            "page": 17,
            "distance": 0.45
        }
    ]
    """

    expanded_queries = expand_query(query)


    print("\n" + "=" * 70)
    print("EXPANDED QUERIES")
    print("=" * 70)

    for i, q in enumerate(
        expanded_queries,
        start=1
    ):

        print(f"{i}. {q}")


    # ========================================================
    # RETRIEVE MORE CANDIDATES
    # ========================================================

    # Retrieve more than final top_k.
    #
    # This is important because query expansion may retrieve
    # several different chunks containing useful information.

    candidate_k = max(
        top_k * 3,
        10
    )


    candidates = []


    # ========================================================
    # SEARCH EACH QUERY
    # ========================================================

    for expanded_query in expanded_queries:

        query_embedding = embedding_model.encode(
            expanded_query
        )


        results = collection.query(

            query_embeddings=[
                query_embedding.tolist()
            ],

            n_results=candidate_k
        )


        documents = results.get(
            "documents",
            [[]]
        )[0]

        metadatas = results.get(
            "metadatas",
            [[]]
        )[0]

        distances = results.get(
            "distances",
            [[]]
        )[0]


        # ----------------------------------------------------
        # Convert ChromaDB results into normal dictionaries
        # ----------------------------------------------------

        for i in range(
            len(documents)
        ):

            document = documents[i]

            metadata = metadatas[i]

            distance = distances[i]


            candidates.append({

                "text": document,

                "source": metadata.get(
                    "source",
                    "Unknown"
                ),

                "page": metadata.get(
                    "page",
                    "Unknown"
                ),

                "distance": float(
                    distance
                ),

                "query": expanded_query
            })


    # ========================================================
    # REMOVE DUPLICATES
    # ========================================================

    unique_results = {}


    for result in candidates:

        # Text is generally unique for each chunk.
        # Using text prevents the same chunk from appearing
        # repeatedly because of multiple expanded queries.

        key = result["text"].strip()


        if key not in unique_results:

            unique_results[key] = result

        else:

            # Keep the result with the better distance.

            if (
                result["distance"]
                <
                unique_results[key]["distance"]
            ):

                unique_results[key] = result


    candidates = list(
        unique_results.values()
    )


    # ========================================================
    # RE-RANK
    # ========================================================

    for result in candidates:

        text = result["text"]

        distance = result["distance"]


        # Smaller Chroma distance = better match.
        #
        # Convert distance into a similarity-like score.

        semantic_score = 1 / (
            1 + distance
        )


        keyword_boost = calculate_keyword_boost(
            text,
            query
        )


        result["ranking_score"] = (
            semantic_score
            + keyword_boost
        )


    # ========================================================
    # SORT RESULTS
    # ========================================================

    candidates.sort(
        key=lambda x: x["ranking_score"],
        reverse=True
    )


    # ========================================================
    # FINAL TOP-K
    # ========================================================

    final_results = candidates[
        :top_k
    ]


    # ========================================================
    # REMOVE INTERNAL FIELDS
    # ========================================================

    cleaned_results = []


    for result in final_results:

        cleaned_results.append({

            "text": result["text"],

            "source": result["source"],

            "page": result["page"],

            "distance": result["distance"]

        })


    return cleaned_results


# ============================================================
# TEST SEARCH
# ============================================================

def main():

    query = input(
        "\nEnter your question: "
    )


    results = search(
        query,
        top_k=5
    )


    print("\n" + "=" * 70)
    print("FINAL RETRIEVAL RESULTS")
    print("=" * 70)


    for i, result in enumerate(
        results,
        start=1
    ):

        print(
            "\n"
            + "-" * 70
        )

        print(
            f"RESULT {i}"
        )

        print(
            f"Source: {result['source']}"
        )

        print(
            f"Page: {result['page']}"
        )

        print(
            f"Distance: {result['distance']:.4f}"
        )

        print("\nText:")

        print(
            result["text"]
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()