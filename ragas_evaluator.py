import os
from pathlib import Path
from typing import Dict, List, Optional

# Default path to evaluation dataset (same directory as this module)
EVALUATION_DATASET_PATH = Path(__file__).resolve().parent / "evaluation_dataset.txt"


def load_evaluation_dataset(file_path: Optional[os.PathLike] = None) -> List[Dict[str, str]]:
    """Load evaluation questions and expected responses from evaluation_dataset.txt.
    File loads without errors; returns list of dicts with keys 'question' and 'expected_response'.
    Used by the evaluation flow for batch evaluation (see README).
    """
    path = Path(file_path) if file_path else EVALUATION_DATASET_PATH
    if not path.exists():
        return []
    items = []
    current_question = None
    current_expected = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("Question:"):
                if current_question is not None and current_expected is not None:
                    items.append({"question": current_question, "expected_response": current_expected})
                current_question = line[9:].strip()
                current_expected = None
            elif line.startswith("Expected response:"):
                current_expected = line[17:].strip()
        if current_question is not None and current_expected is not None:
            items.append({"question": current_question, "expected_response": current_expected})
    return items


def run_batch_evaluation(
    get_answer_fn: Optional[object] = None,
) -> Dict:
    """Load test questions from evaluation_dataset.txt and compute metrics end-to-end.
    get_answer_fn(question) -> (answer: str, contexts: List[str]). If None, uses placeholder (answer="", contexts=[]).
    Returns dict with per-question summary and aggregate (mean) for each metric.
    """
    items = load_evaluation_dataset()
    if not items:
        return {"error": "No questions loaded from evaluation_dataset.txt", "per_question": [], "aggregate": {}}
    per_question = []
    metric_sums = {}
    metric_counts = {}
    for i, item in enumerate(items):
        q = item["question"]
        if get_answer_fn:
            try:
                answer, contexts = get_answer_fn(q)
            except Exception as e:
                per_question.append({"question": q[:80], "metrics": {"error": str(e)[:200]}})
                continue
        else:
            answer, contexts = "", [""]
        scores = evaluate_response_quality(q, answer, contexts if isinstance(contexts, list) else [contexts])
        per_question.append({"question": q[:80] + ("..." if len(q) > 80 else ""), "metrics": scores})
        if "error" not in scores:
            for k, v in scores.items():
                if isinstance(v, (int, float)):
                    metric_sums[k] = metric_sums.get(k, 0) + v
                    metric_counts[k] = metric_counts.get(k, 0) + 1
    aggregate = {k: metric_sums[k] / metric_counts[k] for k in metric_sums if metric_counts.get(k)}
    return {"per_question": per_question, "aggregate": aggregate}


# RAGAS imports
try:
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings
    from ragas import SingleTurnSample
    from ragas.metrics import ResponseRelevancy, Faithfulness
    from ragas import evaluate
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

try:
    from ragas.metrics import BleuScore, RougeScore
    EXTRA_METRICS_AVAILABLE = True
except ImportError:
    EXTRA_METRICS_AVAILABLE = False


def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics (at least Response Relevancy and Faithfulness).
    Accepts (question, retrieved context, model answer) and returns structured result with metric names and values.
    Handles empty or malformed inputs with a clear error message (no crashes).
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available. Install with: pip install ragas datasets"}

    question = (question or "").strip()
    answer = (answer or "").strip()
    if not isinstance(contexts, list):
        return {"error": "contexts must be a list of strings"}
    contexts = [c if isinstance(c, str) else str(c) for c in contexts]
    if not contexts:
        contexts = [""]

    if not question:
        return {"error": "question cannot be empty"}
    if not answer:
        return {"error": "answer cannot be empty"}

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("CHROMA_OPENAI_API_KEY")
    if not api_key:
        return {"error": "OPENAI_API_KEY or CHROMA_OPENAI_API_KEY not set"}

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(
        model="gpt-3.5-turbo",
        api_key=api_key,
        temperature=0,
        openai_api_base="https://openai.vocareum.com/v1",
    ))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key,
            openai_api_base="https://openai.vocareum.com/v1",
        )
    )

    metrics = [
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        Faithfulness(llm=evaluator_llm),
    ]
    if EXTRA_METRICS_AVAILABLE:
        try:
            metrics.append(BleuScore())
        except Exception:
            pass
        try:
            metrics.append(RougeScore())
        except Exception:
            pass

    try:
        dataset = Dataset.from_dict({
            "user_input": [question],
            "response": [answer],
            "retrieved_contexts": [contexts],
        })
        result = evaluate(dataset, metrics=metrics)
        out: Dict[str, float] = {}
        if hasattr(result, "to_pandas"):
            df = result.to_pandas()
            for col in df.columns:
                if col not in ("user_input", "response", "retrieved_contexts"):
                    try:
                        val = df[col].iloc[0]
                        if isinstance(val, (int, float)):
                            out[col] = float(val)
                    except Exception:
                        pass
        if hasattr(result, "scores") and isinstance(result.scores, dict):
            for k, v in result.scores.items():
                if isinstance(v, (list, tuple)) and len(v) > 0:
                    v0 = v[0]
                    if isinstance(v0, (int, float)):
                        out[k] = float(v0)
                elif isinstance(v, (int, float)):
                    out[k] = float(v)
        return out if out else {"response_relevancy": 0.0, "faithfulness": 0.0}
    except Exception as e:
        try:
            sample = SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )
            out = {}
            for m in [ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings), Faithfulness(llm=evaluator_llm)]:
                if hasattr(m, "single_turn_score"):
                    s = m.single_turn_score(sample)
                    if isinstance(s, (int, float)):
                        out[m.name if hasattr(m, "name") else type(m).__name__.lower()] = float(s)
            return out if out else {"error": str(e)[:200]}
        except Exception as e2:
            return {"error": f"Evaluation failed: {str(e2)[:200]}"}
