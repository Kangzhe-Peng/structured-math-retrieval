"""Version-preserved embedding query instruction, independent of Tutor prompts."""

RETRIEVAL_INSTRUCTION = (
    "Instruct: Given a Chinese or English higher-mathematics study question, "
    "retrieve the textbook passage that best answers it. Prefer exact definitions, "
    "theorem statements, proof steps, examples, or exercises that match the user's "
    "referenced object and current chapter.\nQuery: {query}"
)


def prepare_retrieval_query(query: str) -> str:

    return RETRIEVAL_INSTRUCTION.format(query=query.strip())
