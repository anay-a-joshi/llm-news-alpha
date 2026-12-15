# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: llm_scorer.py (asks each Gemma model the paper's question, headline by headline)
# ==============================================================================

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import config


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
ANSWER_PATTERN = re.compile(r"\b(YES|NO|UNKNOWN)\b")


def read_first_answer(reply_text):
    # So, the paper only reads the first line, and only YES, NO or UNKNOWN counts.
    first_line = (reply_text or "").strip().splitlines()[0] if (reply_text or "").strip() else ""
    found_word = ANSWER_PATTERN.search(first_line.upper().replace('"', " "))
    return found_word.group(1) if found_word else "UNKNOWN"


def model_slug_of(model_tag):
    return model_tag.replace(":", "_").replace(".", "")


# ------------------------------------------------------------------------------
# The scorer
# ------------------------------------------------------------------------------
class OllamaHeadlineScorer:
    """Scores headlines with one local model, saving often so nothing is lost if it stops."""

    def __init__(self, model_tag, host=config.OLLAMA_HOST, worker_count=config.SCORER_WORKERS,
                 ask_function=None):
        self.model_tag = model_tag
        self.host = host
        self.worker_count = worker_count
        # In my opinion, letting tests swap in a fake model keeps the unit tests offline.
        self.ask_function = ask_function or self.ask_ollama
        self.http_session = requests.Session()

    def check_model_ready(self):
        try:
            tag_reply = self.http_session.get(f"{self.host}/api/tags", timeout=10)
            tag_reply.raise_for_status()
        except requests.RequestException:
            return False, "Oops! Ollama Is Not Running. Start It With: OLLAMA_NUM_PARALLEL=4 ollama serve"
        installed_tags = {model_entry.get("name") for model_entry in tag_reply.json().get("models", [])}
        if self.model_tag not in installed_tags:
            return False, f"Oops! {self.model_tag} Is Not Downloaded. Run: ollama pull {self.model_tag}"
        return True, "ready"

    def ask_ollama(self, prompt_text):
        request_body = {"model": self.model_tag, "stream": False, "keep_alive": "30m",
                        "messages": [{"role": "user", "content": prompt_text}],
                        "options": config.OLLAMA_OPTIONS}
        for attempt_number in range(3):
            try:
                chat_reply = self.http_session.post(f"{self.host}/api/chat", json=request_body, timeout=180)
                chat_reply.raise_for_status()
                return chat_reply.json().get("message", {}).get("content", "")
            except requests.RequestException:
                time.sleep(2 * (attempt_number + 1))
        return None

    def score_one(self, queue_row):
        prompt_text = config.PAPER_PROMPT.format(company_name=queue_row["company_name"],
                                                 headline=queue_row["headline"])
        reply_text = self.ask_function(prompt_text)
        if reply_text is None:
            return None
        answer_word = read_first_answer(reply_text)
        return {"row_id": queue_row["row_id"], "answer": answer_word,
                "llm_score": config.ANSWER_TO_SCORE[answer_word],
                "raw_reply": reply_text.strip().replace("\n", " ")[:80]}

    def run(self, eligible_frame, output_path, row_limit, minute_budget=None, show_progress=print):
        # Let's resume from whatever was already scored.
        finished_ids = set()
        if output_path.exists():
            finished_ids = set(pd.read_csv(output_path, usecols=["row_id"])["row_id"].astype(str))
        target_frame = eligible_frame.head(row_limit)
        todo_frame = target_frame[~target_frame["row_id"].astype(str).isin(finished_ids)]
        show_progress(f"  model = {self.model_tag}")
        show_progress(f"  target rows = {len(target_frame):,}, already scored = {len(target_frame) - len(todo_frame):,}, "
                      f"left = {len(todo_frame):,}")
        if todo_frame.empty:
            return 0

        start_clock = time.time()
        pending_rows, scored_count, failed_count = [], 0, 0
        write_header = not output_path.exists()

        def flush_rows():
            nonlocal pending_rows, write_header
            if pending_rows:
                pd.DataFrame(pending_rows).to_csv(output_path, mode="a", header=write_header, index=False)
                write_header, pending_rows = False, []

        with ThreadPoolExecutor(max_workers=self.worker_count) as worker_pool:
            row_iterator = iter(todo_frame.to_dict("records"))
            running_jobs = {}
            # So, only a few jobs are in flight at once, so a time budget can stop it cleanly.
            for _ in range(self.worker_count * 2):
                next_row = next(row_iterator, None)
                if next_row is not None:
                    running_jobs[worker_pool.submit(self.score_one, next_row)] = next_row
            while running_jobs:
                finished_job = next(as_completed(running_jobs))
                running_jobs.pop(finished_job)
                job_result = finished_job.result()
                if job_result is None:
                    failed_count += 1
                else:
                    pending_rows.append(job_result)
                    scored_count += 1
                if scored_count and scored_count % config.CHECKPOINT_EVERY == 0:
                    flush_rows()
                    elapsed_minutes = (time.time() - start_clock) / 60
                    per_minute = scored_count / max(elapsed_minutes, 1e-9)
                    minutes_left = (len(todo_frame) - scored_count) / max(per_minute, 1e-9)
                    show_progress(f"  scored = {scored_count:,} / {len(todo_frame):,}, rate = {per_minute:,.1f} per minute, "
                                  f"time left = {minutes_left:,.1f} minutes")
                out_of_time = minute_budget is not None and (time.time() - start_clock) / 60 >= minute_budget
                if not out_of_time:
                    next_row = next(row_iterator, None)
                    if next_row is not None:
                        running_jobs[worker_pool.submit(self.score_one, next_row)] = next_row
        flush_rows()
        show_progress(f"  finished this run: scored = {scored_count:,}, failed = {failed_count:,}, "
                      f"minutes = {(time.time() - start_clock) / 60:,.2f}")
        return scored_count
