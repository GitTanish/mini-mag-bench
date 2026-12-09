import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Protocol

import tiktoken
from openai import OpenAI

import config
from trace_db import TraceDB

client = OpenAI(
    base_url=config.BASE_URL,
    api_key=os.environ.get(config.API_KEY_ENV),
    max_retries=5,
)
ENC = tiktoken.get_encoding("cl100k_base")

# Pace each model independently so per-model quotas are respected.
_INTERVALS = {
    config.GEN_MODEL: config.CALL_INTERVAL_SEC,
    config.JUDGE_MODEL: config.JUDGE_CALL_INTERVAL_SEC,
}
_last_call: dict[str, float] = {}

_judge_client: OpenAI | None = None


def get_judge_client() -> OpenAI:
    global _judge_client
    if _judge_client is None:
        _judge_client = OpenAI(
            base_url=config.JUDGE_BASE_URL,
            api_key=os.environ.get(config.JUDGE_API_KEY_ENV),
            max_retries=5,
        )
    return _judge_client


def throttle(model: str) -> None:
    wait = _INTERVALS.get(model, config.CALL_INTERVAL_SEC) - (
        time.perf_counter() - _last_call.get(model, 0.0)
    )
    if wait > 0:
        time.sleep(wait)
    _last_call[model] = time.perf_counter()


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


def pack_to_budget(lines: list[str], max_tokens: int) -> str:
    """Packs ranked memory lines until the strict iso-token cap is reached."""
    packed, used = [], 0
    for line in lines:
        t = count_tokens(line + "\n")
        if used + t > max_tokens:
            break
        packed.append(line)
        used += t
    return "\n".join(packed)


class MemorySystem(Protocol):
    name: str

    def reset(self) -> None: ...
    def ingest(self, turn: dict) -> None: ...
    def retrieve(self, query: str, max_tokens: int, gold_evidence: list[str]) -> tuple[str, list[str]]: ...


class BlindSystem:
    """Lower bound: returns empty context to measure parametric guessing."""
    name = "0_blind"

    def reset(self) -> None:
        pass

    def ingest(self, turn: dict) -> None:
        pass

    def retrieve(self, query: str, max_tokens: int, gold_evidence: list[str]) -> tuple[str, list[str]]:
        return "", []


class OracleSystem:
    """Upper bound: injects ground-truth LoCoMo evidence turns directly."""
    name = "4_oracle"

    def __init__(self):
        self.turns_by_id: dict[str, dict] = {}

    def reset(self) -> None:
        self.turns_by_id.clear()

    def ingest(self, turn: dict) -> None:
        self.turns_by_id[turn["dia_id"]] = turn

    def retrieve(self, query: str, max_tokens: int, gold_evidence: list[str]) -> tuple[str, list[str]]:
        lines, used_ids = [], []
        for dia_id in gold_evidence:
            t = self.turns_by_id.get(dia_id)
            if t:
                lines.append(f"[{t['session_time']}] {t['speaker']} ({dia_id}): {t['text']}")
                used_ids.append(dia_id)
        return pack_to_budget(lines, max_tokens), used_ids


def parse_turns(conversation: dict) -> list[dict]:
    """Flattens LoCoMo's session_1..session_N keys in strict chronological order."""
    session_nums = sorted(
        int(m.group(1))
        for k in conversation
        if (m := re.fullmatch(r"session_(\d+)", k))
    )
    turns = []
    for num in session_nums:
        session_time = conversation.get(f"session_{num}_date_time", "unknown")
        for turn in conversation[f"session_{num}"]:
            # Include image caption if present so multimodal turns aren't blank
            text = turn.get("text", "")
            if turn.get("blip_caption"):
                text = f"{text} [Image: {turn['blip_caption']}]".strip()
            turns.append({
                "dia_id": turn["dia_id"],
                "speaker": turn["speaker"],
                "text": text,
                "session_time": session_time,
            })
    return turns


def generate_answer(question: str, context: str) -> str:
    sys_prompt = (
        "Answer the question concisely using ONLY the provided conversation memories. "
        "If the memories do not contain the answer, reply 'Unanswerable'."
    )
    user_prompt = f"Memories:\n{context or '(none)'}\n\nQuestion: {question}"
    throttle(config.GEN_MODEL)
    resp = client.chat.completions.create(
        model=config.GEN_MODEL,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def judge_answer(question: str, gold: str, prediction: str, category: str) -> bool:
    """Binary LLM-as-a-Judge; handles adversarial abstention explicitly."""
    if category == "adversarial":
        rubric = "The question has a false premise and is unanswerable. Reply YES only if the prediction abstains or states it is unanswerable; otherwise NO."
    else:
        rubric = "Reply YES if the prediction is factually equivalent to the gold answer (ignore minor phrasing differences); otherwise NO."

    prompt = (
        f"{rubric}\n\nQuestion: {question}\nGold Answer: {gold}\n"
        f"Prediction: {prediction}\n\nReply with ONLY YES or NO."
    )
    throttle(config.JUDGE_MODEL)
    resp = get_judge_client().chat.completions.create(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content.strip().upper().startswith("YES")


def run_benchmark(systems: list[MemorySystem]) -> None:
    data = json.loads(config.DATA_PATH.read_text(encoding="utf-8"))[: config.CONVERSATION_LIMIT]
    db = TraceDB(config.TRACE_DB_PATH)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for sys in systems:
        correct, total = 0, 0
        for sample in data:
            sys.reset()
            for turn in parse_turns(sample["conversation"]):
                sys.ingest(turn)

            for idx, qa in enumerate(sample["qa"][: config.QA_LIMIT]):
                cat = config.LOCOMO_CATEGORIES.get(qa["category"], "unknown")
                # Category 5 uses 'adversarial_answer' instead of 'answer'
                gold = str(qa.get("answer") or qa.get("adversarial_answer", ""))
                evidence = qa.get("evidence", [])

                t0 = time.perf_counter()
                ctx, ret_ids = sys.retrieve(qa["question"], config.MAX_CONTEXT_TOKENS, evidence)
                pred = generate_answer(qa["question"], ctx)
                latency_ms = (time.perf_counter() - t0) * 1000

                ok = judge_answer(qa["question"], gold, pred, cat)
                correct += int(ok)
                total += 1

                db.log({
                    "run_id": run_id,
                    "system_name": sys.name,
                    "sample_id": sample["sample_id"],
                    "qa_index": idx,
                    "category": cat,
                    "question": qa["question"],
                    "gold_answer": gold,
                    "gold_evidence": evidence,
                    "retrieved_turn_ids": ret_ids,
                    "context_text": ctx,
                    "context_tokens": count_tokens(ctx),
                    "prediction": pred,
                    "is_correct": ok,
                    "latency_ms": latency_ms,
                })

        print(f"[{sys.name}] Accuracy: {correct}/{total} ({100 * correct / max(total, 1):.1f}%)")

    db.close()


if __name__ == "__main__":
    from systems import NaiveRAG

    run_benchmark([BlindSystem(), NaiveRAG(), OracleSystem()])
