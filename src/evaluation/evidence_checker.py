import re


def check_evidence(answer, context):
    """
    Simple evidence checker.

    Checks how much of the generated answer is
    supported by the retrieved context.
    """

    # Convert everything to lowercase
    answer_lower = answer.lower()
    context_lower = context.lower()

    # Split answer into sentences
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())

    supported = []
    unsupported = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # Extract important words
        words = re.findall(
            r'\b[a-zA-Z]{4,}\b',
            sentence.lower()
        )

        if not words:
            continue

        # Count how many important words
        # appear in the retrieved context
        matches = sum(
            1 for word in words
            if word in context_lower
        )

        support_ratio = matches / len(words)

        if support_ratio >= 0.50:
            supported.append(sentence)
        else:
            unsupported.append(sentence)

    total = len(supported) + len(unsupported)

    if total == 0:
        score = 0.0
    else:
        score = len(supported) / total

    return {
        "support_score": round(score, 2),
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "evidence_sufficient": score >= 0.60
    }