import json
import re

from ollama import chat


MODEL_NAME = "qwen2.5:3b"


def extract_json(text):
    """
    Extract JSON from the model response.

    Handles cases where Qwen puts JSON inside
    markdown code fences.
    """

    text = text.strip()

    # Remove markdown code fences
    text = re.sub(
        r"```json\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"```\s*",
        "",
        text
    )

    # Find the JSON object
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1:
        text = text[start:end + 1]

    return text.strip()


def evaluate_answer(query, answer, context):
    """
    Strictly evaluate a generated RAG answer.

    Checks:
    1. Relevance
    2. Faithfulness
    3. Evidence sufficiency
    4. Query-answer consistency
    5. Unsupported claims
    """

    prompt = f"""
You are a STRICT evaluator for a government-policy RAG system.

Your job is to determine whether the generated answer actually answers
the user's question using ONLY the retrieved context.

============================================================
USER QUESTION
============================================================
{query}

============================================================
GENERATED ANSWER
============================================================
{answer}

============================================================
RETRIEVED CONTEXT
============================================================
{context}

============================================================
EVALUATION RULES
============================================================

1. RELEVANCE

Does the answer directly answer what the user asked?

Score:
0.0 = completely irrelevant
0.5 = partially relevant
1.0 = directly answers the question


2. FAITHFULNESS

Are the factual claims in the answer explicitly supported by
the retrieved context?

Do NOT use outside knowledge.

Score:
0.0 = unsupported
0.5 = partially supported
1.0 = fully supported


3. EVIDENCE SUFFICIENCY

Does the retrieved context contain enough information to answer
the user's question?

Return:

true
or
false


4. QUERY_ANSWER_CONSISTENCY

This is a CRITICAL CHECK.

Compare the main subject of the USER QUESTION with the main subject
of the GENERATED ANSWER.

The answer must address the SAME:

- entity
- object
- policy
- scheme
- benefit
- subsidy
- eligibility condition
- requested quantity
- requested concept

A related topic is NOT automatically the same topic.

Examples:

Question:
"What subsidy is available for agricultural land?"

Answer:
"Redeemable Housing Vouchers are provided for purchase of houses."

Result:
false

Reason:
The question asks about agricultural land, while the answer discusses
housing purchase.

------------------------------------------------------------

Question:
"What are the four verticals of PMAY-U 2.0?"

Answer:
"The four verticals are BLC, AHP, ARH and ISS."

Result:
true

------------------------------------------------------------

Question:
"What is the income limit for EWS?"

Answer:
"EWS income is up to ₹3 lakh."

Result:
true

------------------------------------------------------------

Question:
"What is the subsidy amount under ISS?"

Answer:
"The maximum loan value is ₹25 lakh."

Result:
false

Reason:
Loan value is not subsidy amount.

------------------------------------------------------------

Question:
"Who is eligible for PMAY-U 2.0?"

Answer:
"Families belonging to EWS, LIG and MIG categories living in
urban areas and having no pucca house are eligible."

Result:
true


5. UNSUPPORTED CLAIMS

List every important factual claim in the answer that cannot be
supported by the retrieved context.

Do NOT mark a claim unsupported merely because it is phrased differently.

But if the answer introduces information that does not appear in
the context, mark it unsupported.


6. OVERALL DECISION

Return "GOOD" ONLY if ALL of the following are satisfied:

- relevance >= 0.8
- faithfulness >= 0.8
- evidence_sufficiency == true
- query_answer_consistency == true
- no major unsupported claims

Otherwise return "BAD".


============================================================
IMPORTANT
============================================================

Never assume two concepts are equivalent merely because they are related.

Examples:

agricultural land != house

land subsidy != housing subsidy

loan amount != subsidy amount

EWS != LIG != MIG

BLC != AHP

PMAY-U != PMAY-G

eligibility != financial assistance

house value != loan value

loan value != subsidy value


If the context does not contain enough information to answer the
question, the correct evaluation is:

evidence_sufficiency = false

The generated answer should NOT invent an answer.

============================================================
OUTPUT
============================================================

Return ONLY valid JSON.

Required format:

{{
    "relevance": 0.0,
    "faithfulness": 0.0,
    "evidence_sufficiency": true,
    "query_answer_consistency": true,
    "unsupported_claims": [],
    "reasoning": "...",
    "overall": "GOOD"
}}
"""

    try:

        response = chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        content = response["message"]["content"]

        # ----------------------------------------------------
        # Extract JSON safely
        # ----------------------------------------------------

        content = extract_json(content)

        evaluation = json.loads(content)

        # ----------------------------------------------------
        # Safety validation
        # ----------------------------------------------------

        required_keys = [
            "relevance",
            "faithfulness",
            "evidence_sufficiency",
            "query_answer_consistency",
            "unsupported_claims",
            "reasoning",
            "overall"
        ]

        for key in required_keys:

            if key not in evaluation:

                raise ValueError(
                    f"Missing evaluation field: {key}"
                )

        # ----------------------------------------------------
        # FORCE BAD when consistency fails
        # ----------------------------------------------------

        if not evaluation["query_answer_consistency"]:

            evaluation["overall"] = "BAD"

        # ----------------------------------------------------
        # FORCE BAD when evidence is insufficient
        # ----------------------------------------------------

        if not evaluation["evidence_sufficiency"]:

            evaluation["overall"] = "BAD"

        # ----------------------------------------------------
        # FORCE BAD when scores are low
        # ----------------------------------------------------

        if (
            evaluation["relevance"] < 0.8
            or
            evaluation["faithfulness"] < 0.8
        ):

            evaluation["overall"] = "BAD"

        return evaluation

    except Exception as e:

        print(
            f"Evaluation error: {e}"
        )

        return {
            "relevance": 0.0,
            "faithfulness": 0.0,
            "evidence_sufficiency": False,
            "query_answer_consistency": False,
            "unsupported_claims": [
                "Evaluation failed"
            ],
            "reasoning": str(e),
            "overall": "BAD"
        }