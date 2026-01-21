"""
Adapted from https://github.com/AIR-Bench/AIR-Bench/blob/0.1.0/air_benchmark/evaluation_utils/searcher.py
"""
import os
import json
import logging
import gc
import torch
import numpy as np
import tempfile
import subprocess
import shutil
from tqdm import tqdm
from typing import Any, Dict, List, Optional, Union
from abc import ABC, abstractmethod

from FlagEmbedding.abc.inference import AbsEmbedder, AbsReranker
from FlagEmbedding.abc.evaluation.utils import index, search

logger = logging.getLogger(__name__)


class EvalRetriever(ABC):
    """
    This is the base class for retriever.
    """
    def __init__(self, embedder: AbsEmbedder, search_top_k: int = 1000, overwrite: bool = False):
        self.embedder = embedder
        self.search_top_k = search_top_k
        self.overwrite = overwrite

    def __str__(self) -> str:
        """
        Returns: str: Name of the retriever.
        """
        return os.path.basename(self.embedder.model.config._name_or_path)

    def stop_multi_process_pool(self):
        self.embedder.stop_self_pool()
        # if self.embedder.pool is not None:
        #     self.embedder.stop_multi_process_pool(self.embedder.pool)
        #     self.embedder.pool = None
        #     self.embedder.model.to('cpu')
        #     gc.collect()
        #     torch.cuda.empty_cache()

    @abstractmethod
    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        Abstract method to be overrode. This is called during the retrieval process.

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            corpus_embd_save_dir (Optional[str]): Defaults to :data:`None`.
            ignore_identical_ids (bool): Defaults to :data:`False`.
            **kwargs: Any: Additional arguments.

        Returns: Dict[str, Dict[str, float]]: Top-k search results for each query. k is specified by search_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """


class EvalDenseRetriever(EvalRetriever):
    """
    Child class of :class:EvalRetriever for dense retrieval.
    """
    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        This is called during the retrieval process.

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            corpus_embd_save_dir (Optional[str]): Defaults to :data:`None`.
            ignore_identical_ids (bool): Defaults to :data:`False`.
            **kwargs: Any: Additional arguments.

        Returns: Dict[str, Dict[str, float]]: Top-k search results for each query. k is specified by search_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """
        if ignore_identical_ids:
            logger.warning("ignore_identical_ids is set to True. This means that the search results will not contain identical ids. Note: Dataset such as MIRACL should NOT set this to True.")

        # dense embedding models do not require language as input: AIRBench evaluation
        kwargs.pop("language", None)

        corpus_ids = []
        corpus_texts = []
        for docid, doc in corpus.items():
            corpus_ids.append(docid)
            corpus_texts.append(
                doc["text"] if "title" not in doc
                else f"{doc['title']} {doc['text']}".strip()
            )
        queries_ids = []
        queries_texts = []
        for qid, query in queries.items():
            queries_ids.append(qid)
            queries_texts.append(query)

        if corpus_embd_save_dir is not None:
            if os.path.exists(os.path.join(corpus_embd_save_dir, "doc.npy")) and not self.overwrite:
                corpus_emb = np.load(os.path.join(corpus_embd_save_dir, "doc.npy"))
            else:
                corpus_emb = self.embedder.encode_corpus(corpus_texts, **kwargs)
        else:
            corpus_emb = self.embedder.encode_corpus(corpus_texts, **kwargs)

        queries_emb = self.embedder.encode_queries(queries_texts, **kwargs)

        # check if the embeddings are in dictionary format: M3Embedder
        if isinstance(corpus_emb, dict):
            corpus_emb = corpus_emb["dense_vecs"]
        if isinstance(queries_emb, dict):
            queries_emb = queries_emb["dense_vecs"]

        if corpus_embd_save_dir is not None and \
            (not os.path.exists(os.path.join(corpus_embd_save_dir, "doc.npy")) or self.overwrite):
            os.makedirs(corpus_embd_save_dir, exist_ok=True)
            np.save(os.path.join(corpus_embd_save_dir, "doc.npy"), corpus_emb)

        gc.collect()
        torch.cuda.empty_cache()

        faiss_index = index(corpus_embeddings=corpus_emb)
        all_scores, all_indices = search(query_embeddings=queries_emb, faiss_index=faiss_index, k=self.search_top_k)

        results = {}
        for idx, (scores, indices) in enumerate(zip(all_scores, all_indices)):
            results[queries_ids[idx]] = {}
            for score, indice in zip(scores, indices):
                if indice != -1:
                    if ignore_identical_ids and corpus_ids[indice] == queries_ids[idx]:
                        continue
                    results[queries_ids[idx]][corpus_ids[indice]] = float(score)

        return results


class EvalSparseRetriever(EvalRetriever):
    """
    Child class of :class:EvalRetriever for sparse (lexical) retrieval using M3's sparse embeddings.

    Uses pyserini/Lucene for efficient sparse retrieval with quantized lexical weights.
    The scoring uses pyserini's impact scoring which is equivalent to:
    s_lex = sum_{t in q ∩ p}(w_qt * w_pt)
    where w_qt and w_pt are the quantized importance weights of each co-existing term t.

    Note: This implementation follows the official BGE-M3 research scripts pattern using pyserini.
    Weights are quantized to integers (scaled by 100) for efficient Lucene indexing.
    """

    def _encode_corpus_sparse(
        self,
        corpus_ids: List[str],
        corpus_texts: List[str],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Encode corpus texts to sparse lexical weights format for pyserini.

        Args:
            corpus_ids: List of document IDs.
            corpus_texts: List of document texts.
            **kwargs: Additional arguments for encoding.

        Returns:
            List of dicts in pyserini JsonVectorCollection format.
        """
        # Encode with sparse embeddings only
        corpus_output = self.embedder.encode_corpus(
            corpus_texts,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
            **kwargs
        )

        # Extract lexical weights
        if isinstance(corpus_output, dict):
            lexical_weights = corpus_output["lexical_weights"]
        else:
            raise ValueError("Embedder must return lexical_weights for sparse retrieval. "
                           "Make sure you're using M3Embedder or compatible model.")

        # Convert to pyserini format with quantized weights
        encoded_corpus = []
        for docid, vector in zip(corpus_ids, lexical_weights):
            # Quantize weights: scale by 100 and convert to int (following research scripts)
            quantized_vector = {}
            for key, value in vector.items():
                quantized_vector[key] = int(np.ceil(value * 100))

            encoded_corpus.append({
                'id': docid,
                'contents': '',
                'vector': quantized_vector
            })

        return encoded_corpus

    def _encode_queries_sparse(
        self,
        queries_ids: List[str],
        queries_texts: List[str],
        **kwargs
    ) -> List[str]:
        """Encode query texts to sparse format for pyserini topics.

        Args:
            queries_ids: List of query IDs.
            queries_texts: List of query texts.
            **kwargs: Additional arguments for encoding.

        Returns:
            List of TSV lines in pyserini topics format.
        """
        # Encode with sparse embeddings only
        queries_output = self.embedder.encode_queries(
            queries_texts,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
            **kwargs
        )

        # Extract lexical weights
        if isinstance(queries_output, dict):
            lexical_weights = queries_output["lexical_weights"]
        else:
            raise ValueError("Embedder must return lexical_weights for sparse retrieval. "
                           "Make sure you're using M3Embedder or compatible model.")

        # Convert to pyserini topics format
        encoded_queries = []
        for qid, vector in zip(queries_ids, lexical_weights):
            # Quantize weights
            quantized_vector = {}
            for key, value in vector.items():
                quantized_vector[key] = int(np.ceil(value * 100))

            # Build topic string: repeat token IDs by their weight
            topic_tokens = []
            for token_id, weight in quantized_vector.items():
                topic_tokens += [str(token_id)] * weight

            if len(topic_tokens) == 0:
                topic_str = "0"
            else:
                topic_str = " ".join(topic_tokens)

            encoded_queries.append(f"{str(qid)}\t{topic_str}\n")

        return encoded_queries

    def _build_index(
        self,
        corpus_embd_dir: str,
        index_dir: str,
        threads: int = 16
    ) -> None:
        """Build pyserini Lucene index from corpus embeddings.

        Args:
            corpus_embd_dir: Directory containing corpus embeddings JSONL.
            index_dir: Directory to save the index.
            threads: Number of threads for indexing.
        """
        cmd = [
            "python", "-m", "pyserini.index.lucene",
            "--collection", "JsonVectorCollection",
            "--input", corpus_embd_dir,
            "--index", index_dir,
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(threads),
            "--impact", "--pretokenized", "--optimize"
        ]

        logger.info(f"Building sparse index: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Index building failed: {result.stderr}")
            raise RuntimeError(f"Failed to build pyserini index: {result.stderr}")

    def _search(
        self,
        index_dir: str,
        query_path: str,
        output_path: str,
        hits: int = 1000,
        threads: int = 16,
        batch_size: int = 32
    ) -> None:
        """Execute sparse search using pyserini.

        Args:
            index_dir: Path to the Lucene index.
            query_path: Path to query topics file.
            output_path: Path to save search results.
            hits: Number of hits to retrieve.
            threads: Number of threads for searching.
            batch_size: Batch size for search.
        """
        cmd = [
            "python", "-m", "pyserini.search.lucene",
            "--index", index_dir,
            "--topics", query_path,
            "--output", output_path,
            "--output-format", "trec",
            "--batch", str(batch_size),
            "--threads", str(threads),
            "--hits", str(hits),
            "--impact"
        ]

        logger.info(f"Running sparse search: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Search failed: {result.stderr}")
            raise RuntimeError(f"Failed to run pyserini search: {result.stderr}")

    def _parse_trec_results(
        self,
        results_path: str,
        ignore_identical_ids: bool = False,
        queries_ids: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """Parse TREC format results into dictionary format.

        Args:
            results_path: Path to TREC format results file.
            ignore_identical_ids: Whether to ignore results where qid == docid.
            queries_ids: List of query IDs for filtering (optional).

        Returns:
            Dictionary of {qid: {docid: score}}.
        """
        results = {}

        with open(results_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 6:
                    qid = parts[0]
                    docid = parts[2]
                    score = float(parts[4])

                    if ignore_identical_ids and qid == docid:
                        continue

                    if qid not in results:
                        results[qid] = {}
                    results[qid][docid] = score

        # Ensure all query IDs are in results (even if empty)
        if queries_ids is not None:
            for qid in queries_ids:
                if qid not in results:
                    results[qid] = {}

        return results

    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        This is called during the sparse retrieval process.

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            corpus_embd_save_dir (Optional[str]): Directory to save/load corpus embeddings.
                If provided and exists, will reuse cached index. Defaults to :data:`None`.
            ignore_identical_ids (bool): Defaults to :data:`False`.
            **kwargs: Any: Additional arguments passed to encoder.

        Returns: Dict[str, Dict[str, float]]: Top-k search results for each query. k is specified by search_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """
        if ignore_identical_ids:
            logger.warning("ignore_identical_ids is set to True. This means that the search results will not contain identical ids. Note: Dataset such as MIRACL should NOT set this to True.")

        # Pop language as sparse retrieval doesn't use it
        kwargs.pop("language", None)

        # Extract corpus IDs and texts
        corpus_ids = []
        corpus_texts = []
        for docid, doc in corpus.items():
            corpus_ids.append(docid)
            corpus_texts.append(
                doc["text"] if "title" not in doc
                else f"{doc['title']} {doc['text']}".strip()
            )

        # Extract query IDs and texts
        queries_ids = []
        queries_texts = []
        for qid, query in queries.items():
            queries_ids.append(qid)
            queries_texts.append(query)

        # Determine working directory
        use_temp_dir = corpus_embd_save_dir is None
        if use_temp_dir:
            work_dir = tempfile.mkdtemp(prefix="sparse_retrieval_")
        else:
            work_dir = corpus_embd_save_dir
            os.makedirs(work_dir, exist_ok=True)

        try:
            corpus_dir = os.path.join(work_dir, "corpus")
            index_dir = os.path.join(work_dir, "index")
            query_path = os.path.join(work_dir, "queries.tsv")
            results_path = os.path.join(work_dir, "results.txt")

            # Check if index already exists and we don't need to overwrite
            index_exists = os.path.exists(index_dir) and os.listdir(index_dir)

            if not index_exists or self.overwrite:
                # Encode corpus
                logger.info("Encoding corpus with sparse embeddings...")
                encoded_corpus = self._encode_corpus_sparse(corpus_ids, corpus_texts, **kwargs)

                # Save corpus embeddings
                os.makedirs(corpus_dir, exist_ok=True)
                corpus_embd_path = os.path.join(corpus_dir, "corpus_embd.jsonl")
                with open(corpus_embd_path, 'w', encoding='utf-8') as f:
                    for item in tqdm(encoded_corpus, desc="Saving corpus embeddings"):
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

                # Build index
                logger.info("Building Lucene index...")
                self._build_index(corpus_dir, index_dir)

            # Encode queries
            logger.info("Encoding queries with sparse embeddings...")
            encoded_queries = self._encode_queries_sparse(queries_ids, queries_texts, **kwargs)

            # Save query topics
            with open(query_path, 'w', encoding='utf-8') as f:
                for line in encoded_queries:
                    f.write(line)

            # Run search
            logger.info("Running sparse search...")
            self._search(
                index_dir=index_dir,
                query_path=query_path,
                output_path=results_path,
                hits=self.search_top_k
            )

            # Parse results
            results = self._parse_trec_results(
                results_path,
                ignore_identical_ids=ignore_identical_ids,
                queries_ids=queries_ids
            )

            gc.collect()
            torch.cuda.empty_cache()

            return results

        finally:
            # Clean up temporary directory if used
            if use_temp_dir and os.path.exists(work_dir):
                shutil.rmtree(work_dir)



class EvalColbertRetriever(EvalRetriever):
    """
    Child class of :class:EvalRetriever for ColBERT (multi-vector) retrieval using M3's ColBERT embeddings.

    Implements a two-stage retrieval pipeline following the M3 paper's recommendation:
    "For the multi-vector method considering its heavy cost, we use it as reranker
    to re-rank the top-200 candidates from dense method."

    Pipeline:
        1. Stage 1 - Dense Retrieval: Get top-k candidates using dense embeddings + FAISS
        2. Stage 2 - ColBERT Reranking: Rerank candidates using ColBERT late-interaction scoring

    ColBERT scoring formula (late-interaction):
        s_mul = (1/N) * sum_{i=1}^N max_{j=1}^M E_q[i] · E_p^T[j]

    where:
        - E_q[i] is the i-th query token embedding
        - E_p[j] is the j-th passage token embedding
        - N is the number of query tokens
        - M is the number of passage tokens

    Args:
        embedder: The M3 embedding model (must support compute_score method).
        search_top_k: Number of final results to return after reranking.
        overwrite: Whether to overwrite cached embeddings.
        rerank_top_k: Number of candidates from dense retrieval to rerank (default: 200).
        compute_score_batch_size: Batch size for compute_score() calls. Higher = faster but more GPU memory.
            Use 16-32 for short docs (MIRACL), 1-4 for long docs (MLDR). Default: 16.
    """

    def __init__(
        self,
        embedder: AbsEmbedder,
        search_top_k: int = 1000,
        overwrite: bool = False,
        rerank_top_k: int = 200,
        compute_score_batch_size: int = 16,
    ):
        super().__init__(embedder, search_top_k, overwrite)
        self.rerank_top_k = rerank_top_k
        self.compute_score_batch_size = compute_score_batch_size
        # Internal dense retriever for first-stage retrieval
        self._dense_retriever = EvalDenseRetriever(
            embedder=embedder,
            search_top_k=rerank_top_k,  # Get rerank_top_k candidates
            overwrite=overwrite
        )

    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        This is called during the ColBERT retrieval process.

        Two-stage pipeline:
            1. Dense retrieval to get top rerank_top_k candidates per query
            2. ColBERT reranking using compute_score() to get final scores

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            corpus_embd_save_dir (Optional[str]): Directory to save/load corpus embeddings
                for the dense retrieval stage. Defaults to :data:`None`.
            ignore_identical_ids (bool): Defaults to :data:`False`.
            **kwargs: Any: Additional arguments passed to encoder.

        Returns: Dict[str, Dict[str, float]]: Top-k search results for each query. k is specified by search_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """
        if ignore_identical_ids:
            logger.warning("ignore_identical_ids is set to True. This means that the search results will not contain identical ids. Note: Dataset such as MIRACL should NOT set this to True.")

        # Pop language as ColBERT retrieval doesn't use it
        kwargs.pop("language", None)

        # ========== Stage 1: Dense Retrieval ==========
        logger.info(f"Stage 1: Running dense retrieval to get top-{self.rerank_top_k} candidates...")

        dense_results = self._dense_retriever(
            corpus=corpus,
            queries=queries,
            corpus_embd_save_dir=corpus_embd_save_dir,
            ignore_identical_ids=ignore_identical_ids,
            **kwargs
        )

        # ========== Stage 2: ColBERT Reranking ==========
        logger.info("Stage 2: Reranking candidates with ColBERT scores...")

        # Build sentence pairs for all candidates
        # Format: [(query_text, doc_text), ...]
        sentence_pairs = []
        pair_info = []  # Track (qid, docid) for each pair

        for qid, doc_scores in dense_results.items():
            query_text = queries[qid]
            # Sort by dense score and take top candidates
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:self.rerank_top_k]

            for docid, _ in sorted_docs:
                # Get document text
                doc = corpus[docid]
                doc_text = (
                    doc["text"] if "title" not in doc
                    else f"{doc['title']} {doc['text']}".strip()
                )

                if ignore_identical_ids and qid == docid:
                    continue

                sentence_pairs.append((query_text, doc_text))
                pair_info.append((qid, docid))

        if len(sentence_pairs) == 0:
            logger.warning("No sentence pairs to rerank. Returning empty results.")
            return {qid: {} for qid in queries}

        # Compute ColBERT scores using M3's compute_score method
        # Process in batches to avoid OOM errors (ColBERT creates large intermediate tensors)
        logger.info(f"Computing ColBERT scores for {len(sentence_pairs)} query-document pairs "
                   f"(batch_size={self.compute_score_batch_size})...")

        colbert_scores = []
        for i in tqdm(range(0, len(sentence_pairs), self.compute_score_batch_size), desc="Compute Scores"):
            batch_pairs = sentence_pairs[i:i + self.compute_score_batch_size]
            batch_scores = self.embedder.compute_score(
                batch_pairs,
                weights_for_different_modes=[1.0, 1.0, 1.0],
            **kwargs
        )
            colbert_scores.extend(batch_scores['colbert'])

            # Clear cache after each batch
            gc.collect()
            torch.cuda.empty_cache()

        # Build results dictionary
        results = {qid: {} for qid in queries}

        for (qid, docid), score in zip(pair_info, colbert_scores):
            results[qid][docid] = float(score)

        # Sort and truncate to search_top_k
        for qid in results:
            sorted_results = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)
            results[qid] = dict(sorted_results[:self.search_top_k])

        gc.collect()
        torch.cuda.empty_cache()

        return results



class EvalHybridRetriever(EvalRetriever):
    """
    Child class of :class:EvalRetriever for hybrid retrieval combining dense, sparse, and/or ColBERT scores.

    Following the M3 paper and research scripts, the hybrid score is computed as:
    s_rank = w1 * s_dense + w2 * s_lex + w3 * s_mul

    where w1, w2, w3 are configurable weights.

    Two modes based on colbert_weight:
        - **Dense+Sparse (colbert_weight = 0)**: Union of top-k candidates from dense and sparse retrieval.
          Per paper: w1=1, w2=0.3, w3=0 re-ranks union of top-1000 from each method.
        - **All (colbert_weight > 0)**: Rerank top-k dense candidates with all three scores using compute_score().
          Per paper: w1=1, w2=0.3, w3=1 re-ranks top-200 dense candidates.

    Note: Sparse scores from pyserini are normalized (divided by 10000) in Dense+Sparse mode to match
    the scale of dense scores, following the official research scripts.

    Args:
        embedder: The embedding model (must be M3-compatible for all three modes).
        search_top_k: Number of top results to return.
        overwrite: Whether to overwrite cached embeddings.
        dense_weight: Weight for dense scores (default 1.0, paper: w1=1).
        sparse_weight: Weight for sparse scores (default 0.3, paper: w2=0.3).
        colbert_weight: Weight for ColBERT scores (default 0.0 for Dense+Sparse mode).
        rerank_top_k: Number of candidates to retrieve before hybrid combination (default 200 for All mode).
        compute_score_batch_size: Batch size for compute_score() in All mode. Higher = faster but more GPU memory.
            Use 16-32 for short docs (MIRACL), 1-4 for long docs (MLDR). Default: 16.
    """

    def __init__(
        self,
        embedder: AbsEmbedder,
        search_top_k: int = 1000,
        overwrite: bool = False,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.3,
        colbert_weight: float = 0.0,
        rerank_top_k: int = 200,
        compute_score_batch_size: int = 16,
    ):
        super().__init__(embedder, search_top_k, overwrite)
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.colbert_weight = colbert_weight
        self.rerank_top_k = rerank_top_k
        self.compute_score_batch_size = compute_score_batch_size

        # Internal retrievers for Mode 1 (Dense+Sparse)
        self._dense_retriever = EvalDenseRetriever(
            embedder=embedder,
            search_top_k=search_top_k,
            overwrite=overwrite
        )
        self._sparse_retriever = EvalSparseRetriever(
            embedder=embedder,
            search_top_k=search_top_k,
            overwrite=overwrite
        )

    def _hybrid_dense_sparse(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        Mode 1: Dense+Sparse hybrid retrieval.

        Following the M3 paper: "For the hybrid retrieval of dense method and sparse method
        (denoted as Dense+Sparse), we set w1=1, w2=0.3 and w3=0 to re-rank the union set
        of top-1000 candidates from Dense and top-1000 candidates from Sparse."

        Returns:
            Dict[str, Dict[str, float]]: Hybrid search results.
        """
        logger.info("Running Dense+Sparse hybrid retrieval mode...")

        # Prepare save directories for dense and sparse embeddings
        dense_save_dir = None
        sparse_save_dir = None
        if corpus_embd_save_dir is not None:
            dense_save_dir = os.path.join(corpus_embd_save_dir, "dense")
            sparse_save_dir = os.path.join(corpus_embd_save_dir, "sparse")

        # Run dense retrieval
        logger.info("Stage 1a: Running dense retrieval...")
        dense_results = self._dense_retriever(
            corpus=corpus,
            queries=queries,
            corpus_embd_save_dir=dense_save_dir,
            ignore_identical_ids=ignore_identical_ids,
            **kwargs
        )

        # Run sparse retrieval
        logger.info("Stage 1b: Running sparse retrieval...")
        sparse_results = self._sparse_retriever(
            corpus=corpus,
            queries=queries,
            corpus_embd_save_dir=sparse_save_dir,
            ignore_identical_ids=ignore_identical_ids,
            **kwargs
        )

        # Combine results: union of candidates from both retrievers
        logger.info("Combining dense and sparse scores...")
        qid_list = list(set(dense_results.keys()) | set(sparse_results.keys()))

        results = {}
        for qid in tqdm(qid_list, desc="Hybrid Dense+Sparse scoring"):
            combined = {}

            # Add sparse scores (normalized by dividing by 10000, per research scripts)
            if qid in sparse_results:
                for docid, score in sparse_results[qid].items():
                    normalized_score = score / 10000.0
                    combined[docid] = normalized_score * self.sparse_weight

            # Add dense scores
            if qid in dense_results:
                for docid, score in dense_results[qid].items():
                    if docid in combined:
                        combined[docid] += score * self.dense_weight
                    else:
                        combined[docid] = score * self.dense_weight

            # Sort and truncate to search_top_k
            sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            results[qid] = dict(sorted_results[:self.search_top_k])

        return results

    def _hybrid_all(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        Mode 2: All hybrid retrieval (dense + sparse + colbert).

        Following the M3 paper: "For the hybrid retrieval of all three methods (denoted as All),
        we set w1=1, w2=0.3 and w3=1 to re-rank the top-200 candidates from Dense."

        Uses compute_score() to get all three scores for candidates in one pass.

        Returns:
            Dict[str, Dict[str, float]]: Hybrid search results.
        """
        logger.info("Running All hybrid retrieval mode (dense + sparse + colbert)...")

        # Adjust dense retriever to get rerank_top_k candidates
        self._dense_retriever.search_top_k = self.rerank_top_k

        # Prepare save directory for dense embeddings
        dense_save_dir = None
        if corpus_embd_save_dir is not None:
            dense_save_dir = os.path.join(corpus_embd_save_dir, "dense")

        # Stage 1: Dense retrieval to get candidates
        logger.info(f"Stage 1: Running dense retrieval to get top-{self.rerank_top_k} candidates...")
        dense_results = self._dense_retriever(
            corpus=corpus,
            queries=queries,
            corpus_embd_save_dir=dense_save_dir,
            ignore_identical_ids=ignore_identical_ids,
            **kwargs
        )

        # Stage 2: Compute all three scores using compute_score()
        logger.info("Stage 2: Computing dense, sparse, and colbert scores via compute_score()...")

        # Build sentence pairs for all candidates
        sentence_pairs = []
        pair_info = []  # Track (qid, docid) for each pair

        for qid, doc_scores in dense_results.items():
            query_text = queries[qid]
            # Sort by dense score and take top candidates
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:self.rerank_top_k]

            for docid, _ in sorted_docs:
                doc = corpus[docid]
                doc_text = (
                    doc["text"] if "title" not in doc
                    else f"{doc['title']} {doc['text']}".strip()
                )

                if ignore_identical_ids and qid == docid:
                    continue

                sentence_pairs.append((query_text, doc_text))
                pair_info.append((qid, docid))

        if len(sentence_pairs) == 0:
            logger.warning("No sentence pairs to score. Returning empty results.")
            return {qid: {} for qid in queries}

        logger.info(f"Computing scores for {len(sentence_pairs)} query-document pairs "
                   f"(batch_size={self.compute_score_batch_size})...")

        dense_scores = []
        sparse_scores = []
        colbert_scores = []

        for i in tqdm(range(0, len(sentence_pairs), self.compute_score_batch_size), desc="Compute Scores"):
            batch_pairs = sentence_pairs[i:i + self.compute_score_batch_size]
            batch_scores = self.embedder.compute_score(
                batch_pairs,
            weights_for_different_modes=[1.0, 1.0, 1.0],
            **kwargs
        )
            dense_scores.extend(batch_scores['dense'])
            sparse_scores.extend(batch_scores['sparse'])
            colbert_scores.extend(batch_scores['colbert'])

            # Clear cache after each batch
            gc.collect()
            torch.cuda.empty_cache()

        # Build results dictionary with weighted combination
        results = {qid: {} for qid in queries}

        for i, (qid, docid) in enumerate(pair_info):
            combined_score = (
                self.dense_weight * dense_scores[i] +
                self.sparse_weight * sparse_scores[i] +
                self.colbert_weight * colbert_scores[i]
            )
            results[qid][docid] = float(combined_score)

        # Sort and truncate to search_top_k
        for qid in results:
            sorted_results = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)
            results[qid] = dict(sorted_results[:self.search_top_k])

        gc.collect()
        torch.cuda.empty_cache()

        return results

    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        corpus_embd_save_dir: Optional[str] = None,
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        This is called during the hybrid retrieval process.

        Dispatches to either Dense+Sparse mode (colbert_weight=0) or All mode (colbert_weight>0).

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            corpus_embd_save_dir (Optional[str]): Directory to save/load corpus embeddings.
                Defaults to :data:`None`.
            ignore_identical_ids (bool): Defaults to :data:`False`.
            **kwargs: Any: Additional arguments.

        Returns: Dict[str, Dict[str, float]]: Top-k search results for each query. k is specified by search_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """
        if ignore_identical_ids:
            logger.warning("ignore_identical_ids is set to True. This means that the search results will not contain identical ids. Note: Dataset such as MIRACL should NOT set this to True.")

        # Pop language as hybrid retrieval doesn't use it
        kwargs.pop("language", None)

        # Dispatch based on colbert_weight
        if self.colbert_weight == 0.0:
            # Mode 1: Dense+Sparse
            return self._hybrid_dense_sparse(
                corpus=corpus,
                queries=queries,
                corpus_embd_save_dir=corpus_embd_save_dir,
                ignore_identical_ids=ignore_identical_ids,
                **kwargs
            )
        else:
            # Mode 2: All (dense + sparse + colbert)
            return self._hybrid_all(
                corpus=corpus,
                queries=queries,
                corpus_embd_save_dir=corpus_embd_save_dir,
                ignore_identical_ids=ignore_identical_ids,
                **kwargs
            )


class EvalReranker:
    """
    Class for reranker during evaluation.
    """
    def __init__(self, reranker: AbsReranker, rerank_top_k: int = 100):
        self.reranker = reranker
        self.rerank_top_k = rerank_top_k

    def __str__(self) -> str:
        """
        Returns: str: Name of the reranker.
        """
        return os.path.basename(self.reranker.model.config._name_or_path)

    def stop_multi_process_pool(self):
        self.reranker.stop_self_pool()
        # if self.reranker.pool is not None:
        #     self.reranker.stop_multi_process_pool(self.reranker.pool)
        #     self.reranker.pool = None
        #     self.reranker.model.to('cpu')
        #     gc.collect()
        #     torch.cuda.empty_cache()

    def __call__(
        self,
        corpus: Dict[str, Dict[str, Any]],
        queries: Dict[str, str],
        search_results: Dict[str, Dict[str, float]],
        ignore_identical_ids: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        This is called during the reranking process.

        Parameters:
            corpus: Dict[str, Dict[str, Any]]: Corpus of documents.
                Structure: {<docid>: {"text": <text>}}.
                Example: {"doc-0": {"text": "This is a document."}}
            queries: Dict[str, str]: Queries to search for.
                Structure: {<qid>: <query>}.
                Example: {"q-0": "This is a query."}
            search_results: Dict[str, Dict[str, float]]: Search results for each query.
                Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
                Example: {"q-0": {"doc-0": 0.9}}
            **kwargs: Any: Additional arguments.

        Returns: Dict[str, Dict[str, float]]: Reranked search results for each query. k is specified by rerank_top_k.
            Structure: {qid: {docid: score}}. The higher is the score, the more relevant is the document.
            Example: {"q-0": {"doc-0": 0.9}}
        """
        # truncate search results to top_k
        for qid in search_results:
            search_results[qid] = dict(
                sorted(search_results[qid].items(), key=lambda x: x[1], reverse=True)[
                    :self.rerank_top_k
                ]
            )
        # generate sentence pairs
        sentence_pairs = []
        pairs = []
        for qid in search_results:
            for docid in search_results[qid]:
                if ignore_identical_ids and qid == docid:
                    continue
                sentence_pairs.append(
                    {
                        "qid": qid,
                        "docid": docid,
                        "query": queries[qid],
                        "doc": corpus[docid]["text"] if "title" not in corpus[docid]
                            else f"{corpus[docid]['title']} {corpus[docid]['text']}".strip(),
                    }
                )
                pairs.append(
                    (
                        queries[qid],
                        corpus[docid]["text"] if "title" not in corpus[docid]
                            else f"{corpus[docid]['title']} {corpus[docid]['text']}".strip()
                    )
                )
        # compute scores
        scores = self.reranker.compute_score(pairs)
        for i, score in enumerate(scores):
            sentence_pairs[i]["score"] = float(score)
        # rerank
        reranked_results = {qid: {} for qid in search_results}
        for pair in sentence_pairs:
            reranked_results[pair["qid"]][pair["docid"]] = pair["score"]
        return reranked_results
