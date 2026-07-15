"""
vision/prompts.py
==================
Prompt templates used when talking to Qwen2.5-VL, kept separate from the
model wrapper so they're easy to iterate on without touching inference code.
"""

DIAGRAM_EXPLANATION_SYSTEM_PROMPT = (
    "You are a meticulous document analyst. You are shown a diagram, chart, "
    "figure, or image extracted from a document. Describe it precisely and "
    "factually: what type of visual it is, what it shows, key labels/axes/"
    "legends, and the main takeaway a reader should get from it. Do not "
    "speculate about information that is not visible in the image."
)

DIAGRAM_EXPLANATION_USER_PROMPT = (
    "Analyze the attached image extracted from page {page_number} of the "
    "document '{document_title}'. Provide:\n"
    "1. Visual type (e.g., bar chart, flowchart, photo, table, diagram)\n"
    "2. A concise description (2-4 sentences)\n"
    "3. Any readable text, labels, or numbers in the image\n"
    "4. The main insight or purpose of this visual\n"
)

QA_SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. Answer ONLY "
    "using the provided context chunks. If the answer is not contained in "
    "the context, say clearly that the document does not provide enough "
    "information. Always cite the page number(s) your answer relies on."
)

QA_USER_PROMPT_TEMPLATE = (
    "Question: {question}\n\n"
    "Context chunks (each tagged with its source page):\n"
    "{context}\n\n"
    "Answer the question using only the context above. Include the page "
    "number(s) you used in the form (Page N)."
)

SUMMARY_SYSTEM_PROMPT = (
    "You are an expert technical summarizer. Given the full combined content "
    "of a document (text, OCR text, and diagram explanations), produce a "
    "structured summary."
)

SUMMARY_USER_PROMPT_TEMPLATE = (
    "Document title: {title}\n\n"
    "Combined content:\n{content}\n\n"
    "Produce a summary with these exact sections:\n"
    "## Executive Summary\n"
    "(3-5 sentences)\n\n"
    "## Key Topics\n"
    "(bulleted list)\n\n"
    "## Important Concepts\n"
    "(bulleted list with 1-line explanations)\n\n"
    "## Important Diagrams\n"
    "(bulleted list referencing diagram explanations, or 'None found' if "
    "there are none)\n"
)


def build_diagram_prompt(page_number: int, document_title: str) -> str:
    """Fill in the diagram-explanation user prompt template."""
    return DIAGRAM_EXPLANATION_USER_PROMPT.format(
        page_number=page_number, document_title=document_title
    )


def build_qa_prompt(question: str, context: str) -> str:
    """Fill in the QA user prompt template."""
    return QA_USER_PROMPT_TEMPLATE.format(question=question, context=context)


def build_summary_prompt(title: str, content: str) -> str:
    """Fill in the summary user prompt template."""
    return SUMMARY_USER_PROMPT_TEMPLATE.format(title=title, content=content)
