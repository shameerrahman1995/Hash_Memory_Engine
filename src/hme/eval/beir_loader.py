"""Loading and (optionally) downloading BEIR-format datasets.

We deliberately re-implement the *file format* rather than depend on the
``beir`` pip package (which pulls in torch and friends), keeping the whole
evaluation harness offline and light.  The layout is the standard BEIR one:

    <folder>/corpus.jsonl        lines: {"_id", "title", "text", ...}
    <folder>/queries.jsonl       lines: {"_id", "text", ...}
    <folder>/qrels/<split>.tsv   header 'query-id\\tcorpus-id\\tscore' then rows

The in-memory data model returned mirrors BEIR:

    corpus  : ``{doc_id: {"title": str, "text": str}}``
    queries : ``{query_id: text}``
    qrels   : ``{query_id: {doc_id: relevance_int}}``

Only ``json``, ``csv``, ``urllib`` and ``zipfile`` from the standard library
are used.
"""
from __future__ import annotations

import csv
import json
import os
import urllib.request
import zipfile
from typing import Dict, Tuple

__all__ = ["load_beir", "download_beir", "BEIR_URLS"]


# Public UKP (TU Darmstadt) mirror of the BEIR datasets.  Each entry maps a
# short dataset name to its downloadable ``.zip``.
_UKP_BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"

BEIR_URLS: Dict[str, str] = {
    "scifact": f"{_UKP_BASE}/scifact.zip",
    "nfcorpus": f"{_UKP_BASE}/nfcorpus.zip",
    "fiqa": f"{_UKP_BASE}/fiqa.zip",
    "quora": f"{_UKP_BASE}/quora.zip",
    "arguana": f"{_UKP_BASE}/arguana.zip",
    "trec-covid": f"{_UKP_BASE}/trec-covid.zip",
}


def _read_jsonl(path: str):
    """Yield parsed JSON objects from a ``.jsonl`` file, skipping blank lines."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_beir(data_folder: str, split: str = "test") -> Tuple[dict, dict, dict]:
    """Load a BEIR-format dataset from ``data_folder``.

    Reads ``corpus.jsonl``, ``queries.jsonl`` and ``qrels/<split>.tsv``.  Only
    qrels rows with ``score > 0`` count as relevant.  Following the BEIR
    convention the returned ``queries`` dict is filtered to those query ids
    that appear in the loaded qrels split.

    Args:
        data_folder: Directory containing the three BEIR files.
        split: Which qrels split to read (``"test"``, ``"train"``, ...).

    Returns:
        ``(corpus, queries, qrels)`` in the in-memory BEIR data model.
    """
    corpus: Dict[str, dict] = {}
    for row in _read_jsonl(os.path.join(data_folder, "corpus.jsonl")):
        doc_id = row["_id"]
        corpus[doc_id] = {
            "title": row.get("title", "") or "",
            "text": row.get("text", "") or "",
        }

    all_queries: Dict[str, str] = {}
    for row in _read_jsonl(os.path.join(data_folder, "queries.jsonl")):
        all_queries[row["_id"]] = row.get("text", "") or ""

    qrels: Dict[str, Dict[str, int]] = {}
    qrels_path = os.path.join(data_folder, "qrels", f"{split}.tsv")
    with open(qrels_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)  # discard 'query-id\tcorpus-id\tscore'
        for parts in reader:
            if len(parts) < 3:
                continue
            qid, doc_id, raw_score = parts[0], parts[1], parts[2]
            score = int(float(raw_score))
            if score > 0:
                qrels.setdefault(qid, {})[doc_id] = score

    # BEIR convention: evaluate only queries that have qrels in this split.
    queries = {qid: text for qid, text in all_queries.items() if qid in qrels}
    return corpus, queries, qrels


def download_beir(name: str, out_dir: str = "datasets") -> str:
    """Ensure a BEIR dataset is present locally, downloading if necessary.

    Args:
        name: A known dataset name (keys of :data:`BEIR_URLS`) or a full
            ``.zip`` URL.  For a URL the destination folder name is derived
            from the zip's basename.
        out_dir: Parent directory under which ``<name>/`` is created.

    Returns:
        The path to ``out_dir/<name>`` (the folder holding ``corpus.jsonl``).

    If ``corpus.jsonl`` already exists in the target folder the download is
    skipped entirely.  Uses only ``urllib`` + ``zipfile`` from the stdlib.
    """
    if name in BEIR_URLS:
        url = BEIR_URLS[name]
        folder_name = name
    elif name.startswith(("http://", "https://")):
        url = name
        folder_name = os.path.splitext(os.path.basename(url))[0]
    else:
        raise ValueError(
            f"unknown dataset {name!r}; known: {sorted(BEIR_URLS)} "
            f"or pass a full .zip URL"
        )

    dataset_dir = os.path.join(out_dir, folder_name)
    if os.path.exists(os.path.join(dataset_dir, "corpus.jsonl")):
        # Already downloaded (and unzipped): do nothing.
        return dataset_dir

    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, f"{folder_name}.zip")

    # Download the zip to disk.
    urllib.request.urlretrieve(url, zip_path)

    # BEIR zips contain a top-level directory named after the dataset, so we
    # extract into ``out_dir`` and the files land in ``out_dir/<folder_name>``.
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    # Clean up the archive; keep only the unzipped data.
    try:
        os.remove(zip_path)
    except OSError:
        pass

    return dataset_dir
