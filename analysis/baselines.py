# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: baselines.py (the "old" sentiment tools the LLM has to beat)
# ==============================================================================

import numpy as np
import pandas as pd


# ------------------------------------------------------------------------------
# Loughran-McDonald word list
# ------------------------------------------------------------------------------
class LoughranMcDonaldScorer:
    """Counts finance-specific positive and negative words, the classic textual-analysis tool."""

    def __init__(self):
        import pysentiment2
        self.word_counter = pysentiment2.LM()

    def score_headline(self, headline_text):
        word_tokens = self.word_counter.tokenize(str(headline_text))
        count_result = self.word_counter.get_score(word_tokens)
        positive_count, negative_count = int(count_result["Positive"]), int(count_result["Negative"])
        # So, the label follows the paper's scale: more positive words is +1, more negative is -1.
        label_value = int(np.sign(positive_count - negative_count))
        return label_value, positive_count, negative_count

    def score_frame(self, headline_frame):
        scored_rows = [self.score_headline(headline_text) for headline_text in headline_frame["headline"]]
        return pd.DataFrame({"row_id": headline_frame["row_id"].values,
                             "score_lm": [row_value[0] for row_value in scored_rows],
                             "lm_positive_words": [row_value[1] for row_value in scored_rows],
                             "lm_negative_words": [row_value[2] for row_value in scored_rows]})


# ------------------------------------------------------------------------------
# FinBERT (optional, needs torch and transformers)
# ------------------------------------------------------------------------------
class FinBertScorer:
    """A BERT model fine-tuned on financial text; score = P(positive) minus P(negative)."""

    def __init__(self, batch_size=64):
        from transformers import pipeline
        import torch
        device_choice = "mps" if torch.backends.mps.is_available() else -1
        self.classifier = pipeline("text-classification", model="ProsusAI/finbert", top_k=None,
                                   device=device_choice, truncation=True)
        self.batch_size = batch_size

    def score_frame(self, headline_frame, show_progress=print):
        headline_list = headline_frame["headline"].astype(str).tolist()
        net_scores = []
        for batch_start in range(0, len(headline_list), self.batch_size * 20):
            batch_texts = headline_list[batch_start:batch_start + self.batch_size * 20]
            for label_list in self.classifier(batch_texts, batch_size=self.batch_size):
                probability_of = {label_entry["label"].lower(): label_entry["score"] for label_entry in label_list}
                net_scores.append(probability_of.get("positive", 0) - probability_of.get("negative", 0))
            show_progress(f"  finbert scored = {min(batch_start + len(batch_texts), len(headline_list)):,} / {len(headline_list):,}")
        net_array = np.array(net_scores)
        # In my opinion, a weak lean should count as neutral, like the LLM's UNKNOWN.
        label_array = np.where(net_array > 0.5, 1, np.where(net_array < -0.5, -1, 0))
        return pd.DataFrame({"row_id": headline_frame["row_id"].values, "score_finbert": label_array,
                             "finbert_net": net_array})
