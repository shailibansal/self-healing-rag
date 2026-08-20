import json

from ollama import chat


MODEL_NAME = "qwen2.5:3b"


def diagnose_failure(
    question,
    answer,
    context,
    evaluation
):

    prompt = f"""
You are a failure diagnosis component for a
self-healing Retrieval-Augmented Generation system.

We need to determine why a generated answer failed.

QUESTION:
{question}

GENERATED ANSWER:
{answer}

RETRIEVED CONTEXT:
{context}

EVALUATION:
{json.dumps(evaluation, indent=2)}

Choose exactly ONE primary failure type:

1. RETRIEVAL_FAILURE
The required information exists in the available
knowledge base/context, but the retrieved chunks
failed to provide the relevant information.

2. INSUFFICIENT_EVIDENCE
The available context does not contain enough
information to answer the question.

3. GENERATION_FAILURE
The retrieved context contains sufficient information,
but the LLM generated unsupported or incorrect claims.

4. CONFLICTING_EVIDENCE
The retrieved context contains contradictory information.

Return ONLY valid JSON:

{{
    "failure_type": "",
    "confidence": 0.0,
    "reasoning": "",
    "repair_action": ""
}}

For repair_action, suggest ONE practical action.
Examples:

- increase_top_k
- use_query_expansion
- change_chunking
- retrieve_again
- strengthen_grounding_prompt
- retrieve_more_authoritative_evidence
- ask_user_for_clarification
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

    result = response["message"]["content"]

    try:
        return json.loads(result)

    except json.JSONDecodeError:

        return {
            "failure_type": "UNKNOWN",
            "confidence": 0.0,
            "reasoning": "Could not parse diagnosis.",
            "repair_action": "retrieve_again"
        }