"""Lightweight NLP lifecycle classifier and semantic near-duplicate detector (NumPy TF-IDF + Multinomial NB)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd


_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_VOLATILE_TOKENS_RE = re.compile(
    r"\b(?:pid|tid|port|session|tab|id|handle|thread)\s*[=:#]?\s*[0-9a-fA-F]+\b"
    r"|0x[0-9a-fA-F]+\b|\b\d+\b",
    re.IGNORECASE,
)

# Domain corpus mapping diverse forensic log descriptions to file/event lifecycle actions.
_FORENSIC_TRAINING_CORPUS: list[tuple[str, str]] = [
    # create
    ("file created on disk", "create"),
    ("new document created by user", "create"),
    ("created file in directory", "create"),
    ("file creation recorded in filesystem", "create"),
    ("new file written for first time", "create"),
    ("downloaded file saved to downloads folder", "create"),
    ("extracted archive created new file", "create"),
    ("sysmon event id 11 filecreate targetfilename", "create"),
    ("new registry key created", "create"),
    ("mft record allocated for new file", "create"),
    ("document generated and stored on volume", "create"),
    ("installer dropped binary to temp folder", "create"),
    ("payload written to disk by process", "create"),
    ("artifact initialized and saved to folder", "create"),
    # access
    ("file accessed by process", "access"),
    ("document opened for reading", "access"),
    ("read contents of file", "access"),
    ("file viewed in editor", "access"),
    ("opened pdf document for preview", "access"),
    ("process executed binary image", "access"),
    ("script loaded and read from disk", "access"),
    ("browser visited url page opened", "access"),
    ("search page opened in browser", "access"),
    ("file handle opened with read access", "access"),
    ("archive contents listed and read", "access"),
    ("user inspected file properties", "access"),
    ("binary launched from user directory", "access"),
    ("attachment previewed in mail client", "access"),
    # modify
    ("file modified and saved", "modify"),
    ("content updated in document", "modify"),
    ("appended bytes to log file", "modify"),
    ("file renamed on volume", "modify"),
    ("file permissions or attributes changed", "modify"),
    ("document edited and written back to disk", "modify"),
    ("overwrote existing configuration file", "modify"),
    ("registry value modified", "modify"),
    ("archive compressed and updated", "modify"),
    ("file truncated and rewritten", "modify"),
    ("metadata attributes updated on file", "modify"),
    ("data flushed to existing file", "modify"),
    ("settings patched and saved to config", "modify"),
    ("file moved and renamed in directory", "modify"),
    # delete
    ("file deleted from filesystem", "delete"),
    ("document moved to recycle bin", "delete"),
    ("temporary file removed and unlinked", "delete"),
    ("event log cleared or purged", "delete"),
    ("wiped file from directory", "delete"),
    ("deleted registry key", "delete"),
    ("sysmon event id 23 filedelete archived", "delete"),
    ("shredded artifact from temp directory", "delete"),
    ("purged browser history entries", "delete"),
    ("file unlinked from volume", "delete"),
    ("removed stale backup archive", "delete"),
    ("cleared security audit log", "delete"),
    # other (baseline system/session/network events)
    ("user login succeeded", "other"),
    ("user logout session ended", "other"),
    ("workstation boot completed", "other"),
    ("usb device connected to host", "other"),
    ("external drive mounted", "other"),
    ("network outbound tls handshake", "other"),
    ("browser application started", "other"),
    ("cron job or scheduled task triggered", "other"),
    ("service restarted by system", "other"),
    ("dns query resolved host", "other"),
]


def _tokenize_with_ngrams(text: str) -> list[str]:
    cleaned = (text or "").lower().strip()
    words = _WORD_TOKEN_RE.findall(cleaned)
    tokens = list(words)
    # Word bigrams
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]}_{words[i + 1]}")
    # Character 4-grams within words for morphological generalization (e.g. opened/opening)
    for w in words:
        if len(w) >= 4:
            for j in range(len(w) - 3):
                tokens.append(f"c4:{w[j : j + 4]}")
    return tokens


def canonicalize_description(text: str) -> str:
    """Normalize volatile numeric/hex/ID tokens so structurally identical logs align."""
    normalized = _VOLATILE_TOKENS_RE.sub(" <NUM> ", (text or "").strip().lower())
    return re.sub(r"\s+", " ", normalized).strip()


class ForensicTfidfVectorizer:
    """Pure-NumPy L2-normalized TF-IDF vectorizer with word + char n-grams."""

    def __init__(self, max_features: int = 2048):
        self.max_features = max_features
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, texts: Iterable[str]) -> "ForensicTfidfVectorizer":
        docs = [_tokenize_with_ngrams(t) for t in texts]
        n_docs = len(docs)
        df_counts: Counter[str] = Counter()
        tf_totals: Counter[str] = Counter()
        for toks in docs:
            tf_totals.update(toks)
            df_counts.update(set(toks))

        most_common = [
            tok for tok, _ in tf_totals.most_common(self.max_features)
        ]
        self.vocab_ = {tok: idx for idx, tok in enumerate(most_common)}
        idf = np.zeros(len(self.vocab_), dtype=np.float64)
        for tok, idx in self.vocab_.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[tok])) + 1.0
        self.idf_ = idf
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        doc_list = list(texts)
        if not self.vocab_ or not doc_list:
            return np.zeros((len(doc_list), len(self.vocab_)), dtype=np.float64)

        mat = np.zeros((len(doc_list), len(self.vocab_)), dtype=np.float64)
        for row_i, text in enumerate(doc_list):
            counts = Counter(_tokenize_with_ngrams(text))
            for tok, cnt in counts.items():
                col_j = self.vocab_.get(tok)
                if col_j is not None:
                    mat[row_i, col_j] = (1.0 + math.log(cnt)) * self.idf_[col_j]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        self.fit(text_list)
        return self.transform(text_list)


class EventLifecycleClassifier:
    """Multinomial Naive Bayes classifier over TF-IDF features for forensic lifecycle phases."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.vectorizer = ForensicTfidfVectorizer()
        self.classes_: list[str] = []
        self.class_log_prior_: np.ndarray = np.array([], dtype=np.float64)
        self.feature_log_prob_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "EventLifecycleClassifier":
        text_list = list(texts)
        label_list = list(labels)
        X = self.vectorizer.fit_transform(text_list)
        self.classes_ = sorted(set(label_list))
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        class_counts = np.zeros(n_classes, dtype=np.float64)
        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}

        for row_i, lbl in enumerate(label_list):
            ci = class_to_idx[lbl]
            class_counts[ci] += 1.0
            feature_counts[ci] += X[row_i]

        self.class_log_prior_ = np.log(class_counts / class_counts.sum())
        smoothed = feature_counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict_with_confidence(self, texts: Iterable[str]) -> tuple[list[str], list[float]]:
        text_list = list(texts)
        if not text_list or not self.classes_:
            return [], []

        X = self.vectorizer.transform(text_list)
        log_probs = X @ self.feature_log_prob_.T + self.class_log_prior_
        # Softmax per row
        shifted = log_probs - np.max(log_probs, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        best_idx = np.argmax(probs, axis=1)
        preds = [self.classes_[i] for i in best_idx]
        confs = [float(probs[r, i]) for r, i in enumerate(best_idx)]
        return preds, confs


_DEFAULT_CLASSIFIER = EventLifecycleClassifier().fit(
    [t for t, _ in _FORENSIC_TRAINING_CORPUS],
    [lbl for _, lbl in _FORENSIC_TRAINING_CORPUS],
)


def classify_event_descriptions(
    descriptions: Iterable[str],
    min_confidence: float = 0.45,
) -> tuple[list[str], list[float]]:
    """
    Predict forensic lifecycle category (`create`, `access`, `modify`, `delete`, `other`)
    and confidence score for each event description using the trained TF-IDF + NB model.
    """
    desc_list = ["" if pd.isna(d) else str(d) for d in descriptions]
    if not desc_list:
        return [], []
    preds, confs = _DEFAULT_CLASSIFIER.predict_with_confidence(desc_list)
    final_preds = [
        pred if conf >= min_confidence else "other"
        for pred, conf in zip(preds, confs)
    ]
    return final_preds, [round(c, 3) for c in confs]


def find_semantic_near_duplicate_pairs(
    df: pd.DataFrame,
    time_tolerance_seconds: float = 5.0,
    similarity_threshold: float = 0.78,
) -> list[tuple[int, int, float]]:
    """
    Find pairs of unflagged events within `time_tolerance_seconds` that share
    `source_type` (and cleaned `entity_key` if available) and have TF-IDF cosine
    similarity >= `similarity_threshold` on canonicalized descriptions.
    """
    if (
        df.empty
        or len(df) < 2
        or "timestamp_utc" not in df.columns
        or "event_description" not in df.columns
        or "source_type" not in df.columns
    ):
        return []

    work = df[df["timestamp_utc"].notna()].copy()
    if len(work) < 2:
        return []

    work["_canon_desc"] = work["event_description"].fillna("").astype(str).map(canonicalize_description)
    non_empty = work[work["_canon_desc"] != ""].copy()
    if len(non_empty) < 2:
        return []

    group_cols = ["_src_norm"]
    non_empty["_src_norm"] = non_empty["source_type"].fillna("").astype(str).str.strip().str.lower()
    if "entity_key" in non_empty.columns:
        non_empty["_ent_norm"] = (
            non_empty["entity_key"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace("\\", "/", regex=False)
            .str.replace(r"/+", "/", regex=True)
            .str.rstrip("/")
            .str.lower()
        )
        group_cols.append("_ent_norm")

    vec = ForensicTfidfVectorizer(max_features=1024)
    tfidf_mat = vec.fit_transform(non_empty["_canon_desc"].tolist())
    pos_map = {idx: pos for pos, idx in enumerate(non_empty.index)}

    matched_pairs: list[tuple[int, int, float]] = []
    for _, grp in non_empty.groupby(group_cols):
        if len(grp) < 2:
            continue
        grp_sorted = grp.sort_values("timestamp_utc")
        indices = list(grp_sorted.index)
        times = grp_sorted["timestamp_utc"].tolist()

        for i in range(len(indices)):
            idx_a = indices[i]
            t_a = times[i]
            vec_a = tfidf_mat[pos_map[idx_a]]
            for j in range(i + 1, len(indices)):
                t_b = times[j]
                dt = (t_b - t_a).total_seconds()
                if dt > time_tolerance_seconds:
                    break
                idx_b = indices[j]
                sim = float(np.dot(vec_a, tfidf_mat[pos_map[idx_b]]))
                if sim >= similarity_threshold:
                    matched_pairs.append((idx_a, idx_b, round(sim, 3)))

    return matched_pairs
