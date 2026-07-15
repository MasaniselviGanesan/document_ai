"""
benchmark_llm.py
================
Standalone benchmark -- NOT part of the app -- comparing QA latency/quality
between:
    (A) the CURRENT path: Qwen2.5-VL-3B running in text-only mode
        (vision/qwen_vl.py's _generate_text / answer_question), and
    (B) the PROPOSED path: Qwen2.5-1.5B-Instruct served via Ollama.

This exists to answer one question with real numbers instead of assumption:
is the Version 2 "small text LLM via Ollama" proposal actually faster on
this hardware, for this kind of question, by enough to justify building the
router + Ollama client? Per your own real logs, QA is currently taking
80-115s per question -- this script tells us how much of that Ollama alone
would fix.

WHAT IT DOES: loads an already-processed document's saved vector store
(vectors/<doc>.pkl), runs the exact same retrieval + context-building logic
retrieval/qa.py uses (imported directly, not reimplemented, so this is a
true apples-to-apples comparison of the generation step only -- not a
different retrieval path), then times both models answering the same set
of questions with the same retrieved context and the same prompt template
(vision/prompts.py's QA_SYSTEM_PROMPT / QA_USER_PROMPT_TEMPLATE, reused
as-is for Ollama too, so wording differences don't confound the timing
comparison).

PREREQUISITES:
1. Process at least one document through the app first, so a
   vectors/<doc>.pkl file exists.
2. Install Ollama: https://ollama.com/download (Windows installer).
3. Pull the model:
       ollama pull qwen2.5:1.5b-instruct
4. Make sure Ollama is running (it starts automatically after install /
   on login on Windows; verify with `ollama list` in a terminal).

USAGE:
    python benchmark_llm.py
    python benchmark_llm.py --doc "vectors/qwen.pkl"
    python benchmark_llm.py --questions questions.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

from config import settings
from embedding.embedder import BGEEmbedder
from retrieval.vector_store import VectorStore
from retrieval.qa import QuestionAnsweringEngine
from vision.prompts import QA_SYSTEM_PROMPT, build_qa_prompt

DEFAULT_QUESTIONS = [
    "What is the main purpose of this document?",
    "Summarize the key points in two sentences.",
    "What methodology or approach does this document describe?",
    "Are there any limitations or caveats mentioned?",
    "What conclusions does the document reach?",
]

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b-instruct"


def find_latest_vector_store() -> Path | None:
    """Pick the most recently modified vectors/*.pkl file, if any."""
    vectors_dir = Path("vectors")
    candidates = sorted(vectors_dir.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def check_ollama_available() -> bool:
    """Quick check that Ollama is running and the target model is pulled."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if not any(OLLAMA_MODEL in m for m in models):
            print(
                f"WARNING: Ollama is running but '{OLLAMA_MODEL}' isn't pulled yet.\n"
                f"Run: ollama pull {OLLAMA_MODEL}\n"
                f"Models currently available: {models}\n"
            )
            return False
        return True
    except requests.exceptions.ConnectionError:
        print(
            "ERROR: Could not connect to Ollama at http://localhost:11434.\n"
            "Is Ollama installed and running? Try `ollama list` in a terminal "
            "to check, or install from https://ollama.com/download.\n"
        )
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR checking Ollama: {exc}")
        return False


def call_ollama(system_prompt: str, user_prompt: str) -> tuple[str, float]:
    """Call Ollama's /api/generate with a combined system+user prompt.

    Returns (response_text, elapsed_seconds). Uses stream=False for a
    simple, single blocking response -- fine for a benchmark; a real
    integration would likely stream tokens to the UI instead.
    """
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    start = time.time()
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": full_prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": settings.qwen_temperature,
                "num_predict": settings.qwen_max_new_tokens,
            },
        },
        timeout=300,
    )
    elapsed = time.time() - start
    resp.raise_for_status()
    return resp.json().get("response", "").strip(), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--doc", type=str, default=None, help="Path to a vectors/<doc>.pkl file"
    )
    parser.add_argument(
        "--questions", type=str, default=None, help="Path to a text file, one question per line"
    )
    args = parser.parse_args()

    # ---- Resolve inputs ----
    doc_path = Path(args.doc) if args.doc else find_latest_vector_store()
    if doc_path is None or not doc_path.exists():
        print(
            "No processed document found. Process at least one PDF through "
            "the app first (this creates vectors/<doc>.pkl), then re-run "
            "this script, optionally with --doc \"vectors/yourdoc.pkl\"."
        )
        sys.exit(1)

    if args.questions:
        questions = [
            line.strip() for line in Path(args.questions).read_text().splitlines() if line.strip()
        ]
    else:
        questions = DEFAULT_QUESTIONS

    print(f"Using document: {doc_path}")
    print(f"Questions: {len(questions)}\n")

    ollama_ok = check_ollama_available()
    if not ollama_ok:
        print("Continuing with CURRENT path only (Ollama comparison will be skipped).\n")

    # ---- Load real components: same retrieval path the app uses ----
    print("Loading embedder and vector store (this may take a moment)...")
    embedder = BGEEmbedder()
    vector_store = VectorStore.load(doc_path)
    print(f"Loaded {len(vector_store)} chunks.\n")

    print("Loading Qwen2.5-VL (current path)... this is the slow part, one-time cost.")
    from vision.qwen_vl import QwenVLEngine

    vlm = QwenVLEngine()
    qa_engine = QuestionAnsweringEngine(embedder, vector_store, vlm)

    # ---- Run the benchmark ----
    results = []
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {question}")

        # Current path: full QA engine (embed query -> FAISS -> Qwen2.5-VL text mode)
        current_start = time.time()
        current_answer = qa_engine.answer(question)
        current_elapsed = time.time() - current_start
        print(f"  CURRENT (Qwen2.5-VL text mode): {current_elapsed:.1f}s")

        row = {
            "question": question,
            "current_elapsed": current_elapsed,
            "current_answer": current_answer.answer,
            "ollama_elapsed": None,
            "ollama_answer": None,
        }

        # Ollama path: same retrieved context, same prompt template, different model
        if ollama_ok:
            query_vec = embedder.embed_query(question)
            search_results = vector_store.search(query_vec, top_k=settings.top_k)
            context = QuestionAnsweringEngine._build_context(search_results)
            user_prompt = build_qa_prompt(question, context)
            try:
                ollama_answer, ollama_elapsed = call_ollama(QA_SYSTEM_PROMPT, user_prompt)
                print(f"  OLLAMA (Qwen2.5-1.5B):           {ollama_elapsed:.1f}s")
                row["ollama_elapsed"] = ollama_elapsed
                row["ollama_answer"] = ollama_answer
            except Exception as exc:  # noqa: BLE001
                print(f"  OLLAMA call failed: {exc}")

        results.append(row)

    # ---- Summary table ----
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    total_current = sum(r["current_elapsed"] for r in results)
    total_ollama = sum(r["ollama_elapsed"] for r in results if r["ollama_elapsed"] is not None)
    n_ollama = sum(1 for r in results if r["ollama_elapsed"] is not None)

    print(f"\nCurrent path total:  {total_current:.1f}s across {len(results)} questions "
          f"({total_current / len(results):.1f}s avg)")
    if n_ollama:
        print(f"Ollama path total:   {total_ollama:.1f}s across {n_ollama} questions "
              f"({total_ollama / n_ollama:.1f}s avg)")
        speedup = total_current / total_ollama if total_ollama > 0 else float("inf")
        print(f"Speedup factor:      {speedup:.1f}x")

    print("\nPer-question detail (answers truncated to 150 chars):\n")
    for r in results:
        print(f"Q: {r['question']}")
        print(f"  Current ({r['current_elapsed']:.1f}s): {r['current_answer'][:150]}")
        if r["ollama_answer"] is not None:
            print(f"  Ollama  ({r['ollama_elapsed']:.1f}s): {r['ollama_answer'][:150]}")
        print()

    # Full, untruncated answers written to a file -- terminal scrollback is
    # easy to lose/truncate, and checking whether Ollama actually follows
    # instructions like "cite the page number(s) you used in the form
    # (Page N)" requires reading the COMPLETE answer, not a 150-char
    # preview.
    results_path = Path("benchmark_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(f"Benchmark results -- document: {doc_path}\n")
        f.write("=" * 78 + "\n\n")
        for r in results:
            f.write(f"QUESTION: {r['question']}\n\n")
            f.write(f"--- CURRENT (Qwen2.5-VL text mode, {r['current_elapsed']:.1f}s) ---\n")
            f.write(r["current_answer"] + "\n\n")
            if r["ollama_answer"] is not None:
                f.write(f"--- OLLAMA (Qwen2.5-1.5B, {r['ollama_elapsed']:.1f}s) ---\n")
                f.write(r["ollama_answer"] + "\n")
            f.write("\n" + "-" * 78 + "\n\n")
    print(f"Full untruncated answers written to: {results_path.resolve()}")

    print(
        "\nRead this before deciding: raw speed is only half the picture. "
        "Read through the actual answer text above for both paths -- a "
        "faster answer that's noticeably worse quality (hallucinated page "
        "citations, missed nuance, ignoring the 'answer only from context' "
        "instruction) may not be a net win. Judge speed and quality "
        "together, not speed alone.\n"
    )


if __name__ == "__main__":
    main()
