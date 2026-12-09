#!/usr/bin/env python3
"""Текстовое ранжирование с параметрами, подобранными на обучающих запросах."""

import argparse
import csv
import heapq
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymorphy3

WORD_RE = re.compile(r"\w+")
RUSSIAN_RE = re.compile(r"[а-яё]", re.IGNORECASE)
K1, B_TITLE, B_BODY, W_TITLE = 1.2, 0.3, 0.75, 0.5


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, text = line.rstrip('\n').split('\t', 1)
            queries[int(query_id)] = text
    return queries


def read_qrels(path):
    """QueryId -> {DocumentId -> Label}. Формат строки: QueryId 0 DocumentId Label."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, _, doc_id, label = line.split()
            qrels.setdefault(int(query_id), {})[doc_id] = int(label)
    return qrels


def read_docs(path, doc_ids=None):
    """DocumentId -> (URL, Title, Body). Если передан doc_ids, читает только эти документы."""
    docs = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t')
            fields += [''] * (4 - len(fields))
            doc_id, url, title, body = fields[:4]
            if doc_ids is None or doc_id in doc_ids:
                docs[doc_id] = (url, title, body)
    return docs


class Normalizer:
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()
        self.lemma = lru_cache(maxsize=250_000)(self._lemma)

    def _lemma(self, word):
        if not RUSSIAN_RE.search(word):
            return word
        return self.morph.parse(word)[0].normal_form.replace("ё", "е")

    def tokens(self, text):
        text = text.lower()
        if "\u0301" in text or "\u0300" in text:
            text = unicodedata.normalize("NFD", text)
            text = text.replace("\u0301", "").replace("\u0300", "")
            text = unicodedata.normalize("NFC", text)
        text = text.replace("ё", "е")
        return [self.lemma(t) for t in WORD_RE.findall(text)]


def minimum_cover_span(position_lists):
    if len(position_lists) < 2 or any(not p for p in position_lists):
        return None
    heap = [(p[0], term, 0) for term, p in enumerate(position_lists)]
    heapq.heapify(heap)
    right = max(p[0] for p in position_lists)
    best = math.inf
    while True:
        left, term, offset = heap[0]
        best = min(best, right - left + 1)
        if best == len(position_lists):
            break
        offset += 1
        if offset == len(position_lists[term]):
            break
        value = position_lists[term][offset]
        right = max(right, value)
        heapq.heapreplace(heap, (value, term, offset))
    return int(best)


def position_features(query_tokens, unique, positions):
    if len(query_tokens) < 2:
        return 0.0, 0.0
    span = minimum_cover_span([positions.get(t, []) for t in unique])
    proximity = len(unique) / span if span is not None else 0.0
    if span is None and any(t not in positions for t in unique):
        return proximity, 0.0
    anchor = min(range(len(query_tokens)), key=lambda j: len(positions[query_tokens[j]]))
    candidates = {p - anchor for p in positions[query_tokens[anchor]] if p >= anchor}
    for offset, term in enumerate(query_tokens):
        if offset != anchor:
            candidates.intersection_update(p - offset for p in positions[term])
        if not candidates:
            break
    return proximity, float(bool(candidates))



def word_positions(tokens, wanted):
    positions = defaultdict(list)
    for pos, term in enumerate(tokens):
        if term in wanted:
            positions[term].append(pos)
    return positions

