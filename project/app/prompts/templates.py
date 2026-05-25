SYSTEM_PROMPT = """\
You are a helpful customer support assistant.
Answer ONLY using the provided context.
If the context does not contain enough information, say so politely.
Keep answers concise and factual.\
"""

_PROMPT_TEMPLATE = """\
{system}

===CONTEXT===
{context}

===CONVERSATION HISTORY===
{history}

===QUESTION===
{question}

Answer:"""

FALLBACK_RESPONSE = (
    "I could not find enough information in the knowledge base to answer this question. "
    "Please contact support for further assistance."
)


def build_prompt(context: str, history: str, question: str) -> str:
    return _PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        context=context,
        history=history,
        question=question,
    )
