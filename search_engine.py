"""DSA I & II Mini Search Engine: Inverted Index + TF-IDF vs Simple Keyword Match."""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_setup import DB_PATH, get_connection

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


class MiniSearchEngine:
    """In-memory inverted index search engine supporting Simple Keyword Match and TF-IDF."""

    def __init__(self, use_stopwords: bool = False) -> None:
        self.use_stopwords = use_stopwords
        self.inverted_index: dict[str, dict[int, int]] = defaultdict(dict)
        self.documents: dict[int, dict[str, Any]] = {}
        self.doc_lengths: dict[int, int] = {}
        self.total_postings: int = 0

    @staticmethod
    def tokenize(text: str, filter_stopwords: bool = False) -> list[str]:
        """Extract lowercase alphanumeric tokens with optional stopword removal."""
        tokens = TOKEN_PATTERN.findall(text.lower())
        if filter_stopwords:
            return [tok for tok in tokens if tok not in DEFAULT_STOPWORDS]
        return tokens

    def clear(self) -> None:
        """Reset all index structures in memory."""
        self.inverted_index = defaultdict(dict)
        self.documents = {}
        self.doc_lengths = {}
        self.total_postings = 0

    def add_document(self, doc_id: int, searchable_text: str, metadata: dict[str, Any]) -> None:
        """Tokenize a document and update inverted index, doc lengths, and metadata store."""
        tokens = self.tokenize(searchable_text, filter_stopwords=self.use_stopwords)
        self.documents[doc_id] = metadata
        self.doc_lengths[doc_id] = max(len(tokens), 1)

        term_counts = Counter(tokens)
        for term, freq in term_counts.items():
            if doc_id not in self.inverted_index[term]:
                self.total_postings += 1
            self.inverted_index[term][doc_id] = freq

    def build_from_db(self, db_path: Path | str = DB_PATH) -> dict[str, Any]:
        """Rebuild the inverted index cleanly from SQLite student_documents + students + placements."""
        self.clear()
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    d.doc_id,
                    d.sl_no,
                    d.title,
                    d.content,
                    d.skills_tag,
                    d.company_tag,
                    s.student_id,
                    s.gender,
                    s.branch,
                    s.college_tier,
                    s.cgpa,
                    s.coding_score,
                    s.communication_score,
                    s.aptitude_score,
                    s.backlogs,
                    s.resume_score,
                    s.internships,
                    s.projects,
                    s.degree_t,
                    s.hsc_s,
                    s.workex,
                    s.specialisation,
                    s.ssc_p,
                    s.hsc_p,
                    s.degree_p,
                    s.etest_p,
                    s.mba_p,
                    p.status,
                    p.placed,
                    p.salary,
                    p.salary_lpa,
                    p.company,
                    p.company_name,
                    p.company_type,
                    p.role_title,
                    p.job_role
                FROM student_documents d
                JOIN students s ON s.sl_no = d.sl_no
                JOIN placements p ON p.sl_no = d.sl_no
                ORDER BY d.doc_id ASC
                """
            ).fetchall()

        for row in rows:
            doc_id = int(row["doc_id"])
            metadata = dict(row)
            searchable_text = " ".join(
                str(part)
                for part in (
                    row["student_id"],
                    row["title"],
                    row["content"],
                    row["skills_tag"],
                    row["company_tag"] or "",
                    row["branch"],
                    row["college_tier"],
                    row["company_type"] or "",
                    row["job_role"] or "",
                    row["degree_t"],
                    row["specialisation"],
                    row["status"],
                    f"workex_{row['workex'].lower()}" if row["workex"] == "Yes" else "fresher",
                )
            )
            self.add_document(doc_id, searchable_text, metadata)

        return self.get_stats()

    def get_stats(self) -> dict[str, Any]:
        """Return inverted index telemetry."""
        total_docs = len(self.documents)
        avg_len = (
            round(sum(self.doc_lengths.values()) / total_docs, 2) if total_docs > 0 else 0.0
        )
        return {
            "total_docs": total_docs,
            "unique_terms": len(self.inverted_index),
            "total_postings": self.total_postings,
            "avg_doc_length": avg_len,
        }

    def _prepare_query_terms(
        self, query: str, filter_stopwords: bool | None = None
    ) -> list[str]:
        use_filter = self.use_stopwords if filter_stopwords is None else filter_stopwords
        tokens = self.tokenize(query, filter_stopwords=use_filter)
        return list(dict.fromkeys(tokens))

    def _matches_filters(
        self,
        doc_id: int,
        branch: str | None = None,
        college_tier: str | None = None,
        status: str | None = None,
    ) -> bool:
        meta = self.documents.get(doc_id)
        if not meta:
            return False
        if branch and branch.lower() != "all" and meta.get("branch") != branch:
            return False
        if college_tier and college_tier.lower() != "all" and meta.get("college_tier") != college_tier:
            return False
        if status and status.lower() != "all" and meta.get("status") != status:
            return False
        return True

    def search_keyword(
        self,
        query: str,
        top_k: int = 10,
        filter_stopwords: bool | None = None,
        branch: str | None = None,
        college_tier: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Rank documents by Simple Keyword Match (matched distinct terms & occurrences)."""
        start = time.perf_counter()
        query_terms = self._prepare_query_terms(query, filter_stopwords=filter_stopwords)

        if not query_terms or not self.documents:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
            return {
                "algorithm": "Simple Keyword Match",
                "query_terms": query_terms,
                "total_hits": 0,
                "time_ms": elapsed_ms,
                "results": [],
            }

        occurrence_scores: dict[int, int] = defaultdict(int)
        matched_terms_map: dict[int, list[str]] = defaultdict(list)

        for term in query_terms:
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            for doc_id, tf in postings.items():
                if not self._matches_filters(doc_id, branch=branch, college_tier=college_tier, status=status):
                    continue
                occurrence_scores[doc_id] += tf
                matched_terms_map[doc_id].append(term)

        ranked_ids = sorted(
            occurrence_scores.keys(),
            key=lambda doc_id: (
                -len(matched_terms_map[doc_id]),
                -occurrence_scores[doc_id],
                doc_id,
            ),
        )

        results = []
        for doc_id in ranked_ids[:top_k]:
            meta = self.documents[doc_id]
            matched_terms = matched_terms_map[doc_id]
            results.append(
                {
                    **meta,
                    "score": float(occurrence_scores[doc_id]),
                    "matched_distinct": len(matched_terms),
                    "matched_terms": matched_terms,
                }
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
        return {
            "algorithm": "Simple Keyword Match",
            "query_terms": query_terms,
            "total_hits": len(ranked_ids),
            "time_ms": elapsed_ms,
            "results": results,
        }

    def search_tfidf(
        self,
        query: str,
        top_k: int = 10,
        filter_stopwords: bool | None = None,
        branch: str | None = None,
        college_tier: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Rank documents by normalized TF-IDF with smoothed IDF."""
        start = time.perf_counter()
        query_terms = self._prepare_query_terms(query, filter_stopwords=filter_stopwords)
        total_docs = len(self.documents)

        if not query_terms or total_docs == 0:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
            return {
                "algorithm": "TF-IDF Ranking",
                "query_terms": query_terms,
                "total_hits": 0,
                "time_ms": elapsed_ms,
                "results": [],
            }

        scores: dict[int, float] = defaultdict(float)
        matched_terms_map: dict[int, list[str]] = defaultdict(list)

        for term in query_terms:
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((total_docs + 1) / (df + 1)) + 1.0
            for doc_id, raw_tf in postings.items():
                if not self._matches_filters(doc_id, branch=branch, college_tier=college_tier, status=status):
                    continue
                doc_len = self.doc_lengths[doc_id]
                tf = raw_tf / doc_len
                scores[doc_id] += tf * idf
                matched_terms_map[doc_id].append(term)

        ranked_ids = sorted(
            scores.keys(),
            key=lambda doc_id: (-scores[doc_id], doc_id),
        )

        results = []
        for doc_id in ranked_ids[:top_k]:
            meta = self.documents[doc_id]
            matched_terms = matched_terms_map[doc_id]
            results.append(
                {
                    **meta,
                    "score": round(scores[doc_id], 6),
                    "matched_distinct": len(matched_terms),
                    "matched_terms": matched_terms,
                }
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
        return {
            "algorithm": "TF-IDF Ranking",
            "query_terms": query_terms,
            "total_hits": len(ranked_ids),
            "time_ms": elapsed_ms,
            "results": results,
        }

    def search_compare(
        self,
        query: str,
        top_k: int = 10,
        filter_stopwords: bool = False,
        branch: str | None = None,
        college_tier: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Run both TF-IDF and Simple Keyword Match side-by-side with optional filters."""
        tfidf_payload = self.search_tfidf(
            query,
            top_k=top_k,
            filter_stopwords=filter_stopwords,
            branch=branch,
            college_tier=college_tier,
            status=status,
        )
        keyword_payload = self.search_keyword(
            query,
            top_k=top_k,
            filter_stopwords=filter_stopwords,
            branch=branch,
            college_tier=college_tier,
            status=status,
        )
        return {
            "query": query,
            "filter_stopwords": filter_stopwords,
            "filters": {
                "branch": branch or "All",
                "college_tier": college_tier or "All",
                "status": status or "All",
            },
            "tokens": tfidf_payload["query_terms"],
            "tfidf": tfidf_payload,
            "keyword": keyword_payload,
            "index_stats": self.get_stats(),
        }
