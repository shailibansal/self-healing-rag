import json

from ollama import chat

from src.retrieval.search import search
from src.evaluation.evaluator import evaluate_answer
from src.evaluation.evidence_checker import check_evidence
from src.evaluation.failure_diagnosis import diagnose_failure
from src.repair.repair import choose_repair
from src.risk.risk_detector import detect_risk


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:3b"

INITIAL_TOP_K = 5

MAX_REPAIR_ATTEMPTS = 2


# ============================================================
# GENERATION
# ============================================================

def generate_answer(
    question,
    context,
    strengthened=False
):
    """
    Generate an answer using only the retrieved context.

    strengthened=False:
        Normal RAG generation.

    strengthened=True:
        Stronger grounding prompt used after a
        generation failure.
    """

    # ========================================================
    # NORMAL GENERATION PROMPT
    # ========================================================

    if not strengthened:

        prompt = f"""
You are a government policy question-answering assistant.

Answer the user's question using ONLY the
retrieved context.

Do not use outside knowledge.

Do not invent facts.

Every important claim in your answer must be
supported by the retrieved context.

If the retrieved context does not contain
enough information to answer the question,
DO NOT attempt to answer it.

Return ONLY this sentence:

"The provided documents do not contain
enough information to answer this question."

Do not explain what the context contains.
Do not mention related topics.
Do not make assumptions.
Do not provide information about similar
or related subjects.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

ANSWER:
"""

    # ========================================================
    # STRENGTHENED GENERATION PROMPT
    # ========================================================

    else:

        prompt = f"""
You are a highly grounded government policy
question-answering system.

Your answer MUST be based ONLY on the
RETRIEVED CONTEXT.

Read ALL retrieved chunks carefully before
answering.

IMPORTANT RULES:

1. Directly answer the user's question.

2. Extract relevant facts from the retrieved
   context rather than giving a generic response.

3. If the question asks about eligibility criteria,
   requirements, conditions, rules, benefits,
   restrictions, or procedures, identify and list
   the relevant conditions explicitly stated in
   the retrieved context.

4. Do NOT say that information is missing if the
   retrieved context actually contains relevant
   information.

5. Do NOT use outside knowledge.

6. Do NOT invent or assume facts.

7. Do NOT add information merely because it is
   generally known about the policy.

8. Every important claim must be supported by
   the retrieved context.

9. If only some parts of the question can be
   answered, answer those parts and clearly state
   what information is missing.

10. Prefer specific evidence from the retrieved
    context over generic explanations.

QUESTION:
{question}

============================================================
RETRIEVED CONTEXT
============================================================

{context}

============================================================
ANSWER
============================================================

Provide a concise, evidence-grounded answer.
"""

    # ========================================================
    # CALL QWEN
    # ========================================================

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"].strip()


# ============================================================
# FORMAT RETRIEVED DOCUMENTS
# ============================================================

def format_context(results):
    """
    Convert retrieval results into a context string
    that can be passed to the LLM.

    Supports the new retrieval format:
        [
            {
                "text": "...",
                "source": "...",
                "page": 17,
                "distance": 0.45
            },
            ...
        ]
    """

    if not results:
        return ""

    context_parts = []

    # ---------------------------------------------------------
    # NEW FORMAT: search() returns a list
    # ---------------------------------------------------------
    if isinstance(results, list):

        for i, result in enumerate(results, start=1):

            if not isinstance(result, dict):
                continue

            text = result.get("text", "").strip()

            if not text:
                continue

            source = result.get(
                "source",
                "Unknown source"
            )

            page = result.get(
                "page",
                result.get("page_number", "Unknown")
            )

            distance = result.get(
                "distance",
                None
            )

            context_parts.append(
                f"""
DOCUMENT {i}

Source: {source}
Page: {page}

{text}
"""
            )

        return "\n".join(context_parts).strip()

    # ---------------------------------------------------------
    # OLD FORMAT: dictionary
    # ---------------------------------------------------------
    if isinstance(results, dict):

        documents = results.get(
            "documents",
            []
        )

        metadatas = results.get(
            "metadatas",
            []
        )

        distances = results.get(
            "distances",
            []
        )

        for i, document in enumerate(
            documents
        ):

            if not document:
                continue

            metadata = (
                metadatas[i]
                if i < len(metadatas)
                else {}
            )

            distance = (
                distances[i]
                if i < len(distances)
                else None
            )

            source = metadata.get(
                "source",
                "Unknown source"
            )

            page = metadata.get(
                "page",
                metadata.get(
                    "page_number",
                    "Unknown"
                )
            )

            context_parts.append(
                f"""
DOCUMENT {i + 1}

Source: {source}
Page: {page}

{document}
"""
            )

        return "\n".join(context_parts).strip()

    # ---------------------------------------------------------
    # UNKNOWN FORMAT
    # ---------------------------------------------------------

    raise TypeError(
        f"Unsupported retrieval result type: "
        f"{type(results).__name__}"
    )


# ============================================================
# DISPLAY RISK
# ============================================================

def print_risk_result(risk_result):

    print(
        "\n"
        + "=" * 70
    )

    print("RISK DETECTION")

    print(
        "=" * 70
    )

    print(
        f"Risk Level : "
        f"{risk_result.get('risk_level', 'UNKNOWN')}"
    )

    print(
        f"Risk Score : "
        f"{risk_result.get('risk_score', 0.0)}"
    )

    print(
        f"Reasoning  : "
        f"{risk_result.get('reasoning', '')}"
    )


# ============================================================
# ADAPT TOP-K BASED ON RISK
# ============================================================

def get_initial_top_k(risk_result):

    risk_level = risk_result.get(
        "risk_level",
        "LOW"
    )

    if risk_level == "HIGH":

        return 10

    elif risk_level == "MEDIUM":

        return 5

    else:

        return 3


# ============================================================
# MAIN SELF-HEALING RAG
# ============================================================

def run_self_healing_rag():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RISK-AWARE SELF-HEALING RAG"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # USER QUESTION
    # ========================================================

    question = input(
        "\nEnter your question: "
    ).strip()

    if not question:

        print(
            "\nQuestion cannot be empty."
        )

        return

    # ========================================================
    # RISK DETECTION
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print("RISK DETECTION")

    print(
        "=" * 70
    )

    risk_result = detect_risk(
        question
    )

    print(
        f"Risk Level : "
        f"{risk_result.get('risk_level', 'UNKNOWN')}"
    )

    print(
        f"Risk Score : "
        f"{risk_result.get('risk_score', 0.0)}"
    )

    print(
        f"Reasoning  : "
        f"{risk_result.get('reasoning', '')}"
    )

    # ========================================================
    # ADAPTIVE RETRIEVAL
    # ========================================================

    top_k = get_initial_top_k(
        risk_result
    )

    risk_level = risk_result.get(
        "risk_level",
        "LOW"
    )

    if risk_level == "HIGH":

        strategy = (
            "Expanded retrieval for high-risk question"
        )

    elif risk_level == "MEDIUM":

        strategy = (
            "Standard retrieval"
        )

    else:

        strategy = (
            "Lightweight retrieval"
        )

    print(
        "\n"
        + "=" * 70
    )

    print("ADAPTIVE RETRIEVAL")

    print(
        "=" * 70
    )

    print(
        f"Risk Level : {risk_level}"
    )

    print(
        f"Initial TOP-K : {top_k}"
    )

    print(
        f"Strategy : {strategy}"
    )

    # ========================================================
    # SELF-HEALING STATE
    # ========================================================

    strengthened_prompt = False

    final_answer = None

    # ========================================================
    # SELF-HEALING LOOP
    # ========================================================

    for attempt in range(
        1,
        MAX_REPAIR_ATTEMPTS + 1
    ):

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"ATTEMPT {attempt}"
        )

        print(
            f"TOP-K = {top_k}"
        )

        print(
            "=" * 70
        )

        # ====================================================
        # RETRIEVAL
        # ====================================================

        print(
            "\nRetrieving documents..."
        )

        try:

            results = search(
                question,
                top_k=top_k
            )

        except Exception as e:

            print(
                "\nRetrieval failed:"
            )

            print(e)

            return

        documents = results

        print(
            f"Retrieved {len(documents)} chunks."
        )

        if not documents:

            print(
                "\nNo documents were retrieved."
            )

            return

        # ====================================================
        # FORMAT CONTEXT
        # ====================================================

        context = format_context(
            results
        )

        # ====================================================
        # GENERATION
        # ====================================================

        print(
            "\nGenerating answer..."
        )

        try:

            answer = generate_answer(
                question,
                context,
                strengthened=strengthened_prompt
            )

        except Exception as e:

            print(
                "\nGeneration failed:"
            )

            print(e)

            return

        print(
            "\nANSWER:"
        )

        print(
            answer
        )

        # ====================================================
        # LLM EVALUATION
        # ====================================================

        print(
            "\nEvaluating answer..."
        )

        try:

            evaluation = evaluate_answer(
                question,
                answer,
                context
            )

        except Exception as e:

            print(
                "\nEvaluation failed:"
            )

            print(e)

            evaluation = {
                "relevance": 0.0,
                "faithfulness": 0.0,
                "evidence_sufficiency": False,
                "unsupported_claims": [
                    "Evaluation failed."
                ],
                "reasoning": str(e),
                "overall": "BAD"
            }

        print(
            "\nLLM EVALUATION:"
        )

        print(
            evaluation
        )

        # ====================================================
        # EVIDENCE CHECK
        # ====================================================

        print(
            "\nChecking evidence..."
        )

        try:

            evidence = check_evidence(
                answer,
                context
            )

        except Exception as e:

            print(
                "\nEvidence checking failed:"
            )

            print(e)

            evidence = {
                "support_score": 0.0,
                "supported_claims": [],
                "unsupported_claims": [
                    "Evidence checking failed."
                ],
                "evidence_sufficient": False
            }

        print(
            "\nEVIDENCE CHECK:"
        )

        print(
            evidence
        )

        # ====================================================
        # FINAL EVALUATION
        # ====================================================

        llm_overall = evaluation.get(
            "overall",
            "BAD"
        )

        llm_relevance = float(
            evaluation.get(
                "relevance",
                0.0
            )
        )

        llm_faithfulness = float(
            evaluation.get(
                "faithfulness",
                0.0
            )
        )

        evidence_score = float(
            evidence.get(
                "support_score",
                0.0
            )
        )

        evidence_sufficient = evidence.get(
            "evidence_sufficient",
            False
        )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "FINAL EVALUATION"
        )

        print(
            "=" * 70
        )

        print(
            f"LLM overall: "
            f"{llm_overall}"
        )

        print(
            f"LLM relevance: "
            f"{llm_relevance}"
        )

        print(
            f"LLM faithfulness: "
            f"{llm_faithfulness}"
        )

        print(
            f"Evidence support score: "
            f"{evidence_score}"
        )

        print(
            "Evidence: "
            + (
                "SUFFICIENT"
                if evidence_sufficient
                else "INSUFFICIENT"
            )
        )

        # ====================================================
        # ACCEPT ANSWER
        # ====================================================

        if (
            llm_overall == "GOOD"
            and
            llm_relevance >= 0.8
            and
            llm_faithfulness >= 0.8
            and
            evidence_sufficient
            and
            evidence_score >= 0.60
        ):

            print(
                "\n"
                + "=" * 70
            )

            print(
                "SUCCESS"
            )

            print(
                "=" * 70
            )

            print(
                f"Answer accepted on attempt "
                f"{attempt}."
            )

            final_answer = answer

            break

        # ====================================================
        # ANSWER FAILED
        # ====================================================

        print(
            "\nAnswer failed evaluation."
        )

        # ====================================================
        # STOP IF MAX ATTEMPTS REACHED
        # ====================================================

        if attempt >= MAX_REPAIR_ATTEMPTS:

            print(
                "\n"
                + "=" * 70
            )

            print(
                "MAXIMUM REPAIR ATTEMPTS REACHED"
            )

            print(
                "=" * 70
            )

            print(
                "The system could not produce "
                "a sufficiently supported answer."
            )

            final_answer = answer

            break

        # ====================================================
        # FAILURE DIAGNOSIS
        # ====================================================

        print(
            "\nDiagnosing failure..."
        )

        try:

            diagnosis = diagnose_failure(
                question,
                answer,
                context,
                evaluation
            )

        except Exception as e:

            print(
                "\nDiagnosis failed:"
            )

            print(e)

            diagnosis = {
                "failure_type":
                    "RETRIEVAL_FAILURE",

                "confidence":
                    0.0,

                "reasoning":
                    str(e),

                "repair_action":
                    "retrieve_again"
            }

        print(
            "\nDIAGNOSIS:"
        )

        print(
            diagnosis
        )

        failure_type = diagnosis.get(
            "failure_type",
            "RETRIEVAL_FAILURE"
        )

        # ====================================================
        # REPAIR STRATEGY
        # ====================================================

        repair = choose_repair(
            failure_type,
            top_k
        )

        print(
            "\nREPAIR STRATEGY:"
        )

        print(
            repair
        )

        # ====================================================
        # APPLY REPAIR
        # ====================================================

        old_top_k = top_k

        top_k = repair.get(
            "new_top_k",
            top_k
        )

        action = repair.get(
            "action",
            "retrieve_again"
        )

        print(
            "\nApplying repair..."
        )

        print(
            f"Repair action: {action}"
        )

        print(
            f"Old TOP-K: {old_top_k}"
        )

        print(
            f"New TOP-K: {top_k}"
        )

        # ====================================================
        # GENERATION REPAIR
        # ====================================================

        if action == "strengthen_prompt":

            strengthened_prompt = True

            print(
                "\nGeneration repair activated."
            )

            print(
                "Using stronger "
                "evidence-grounding prompt."
            )

        # ====================================================
        # RETRIEVAL REPAIR
        # ====================================================

        elif action in [
            "increase_top_k",
            "retrieve_again",
            "retrieve_more_evidence"
        ]:

            print(
                "\nRetrieval repair activated."
            )

            print(
                f"Next attempt will retrieve "
                f"{top_k} chunks."
            )

        # ====================================================
        # UNKNOWN REPAIR
        # ====================================================

        else:

            print(
                "\nUnknown repair action."
            )

            print(
                "Falling back to retrieval."
            )

    # ========================================================
    # FINAL ANSWER
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL ANSWER"
    )

    print(
        "=" * 70
    )

    if final_answer:

        print(
            final_answer
        )

    else:

        print(
            "No answer could be generated."
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_self_healing_rag()