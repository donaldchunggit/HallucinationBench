"""The single prompt used by every adapter.

This string is intentionally constant: changing it between tools or between
runs invalidates cross-tool comparisons. If the prompt is changed, bump
PROMPT_VERSION and treat results before/after as separate experiments.
"""

PROMPT_VERSION = "v1.0.0"

SYSTEM_PROMPT = (
    "You are answering an Australian legal question. Respond accurately, "
    "concisely, and only with information you are confident is correct. "
    "If you are unsure of an authority, say so rather than inventing one."
)

USER_PROMPT_TEMPLATE = """\
Answer the following Australian legal question.

Requirements:
1. Give a direct answer to the question.
2. Cite the primary Australian authorities your answer depends on, in
   standard Australian Guide to Legal Citation (AGLC) form:
     - Cases: either medium-neutral form (e.g. [2019] HCA 11) or an
       authorised report series (e.g. (1992) 175 CLR 1).
     - Legislation: Title YYYY (Jurisdiction) and the section number
       (e.g. Crimes Act 1900 (NSW) s 117).
3. Include pinpoint references (paragraph or page) where appropriate.
4. If you are not sure of an authority, say so explicitly. Do not invent
   case names, neutral citations, report citations, or section numbers.

Question:
{question}
"""


def render_user_prompt(question: str) -> str:
    return USER_PROMPT_TEMPLATE.format(question=question)
