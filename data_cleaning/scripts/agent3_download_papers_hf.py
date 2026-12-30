#!/usr/bin/env python3
r"""
Standalone downloader for:
1) Open-access semiconductor manufacturing academic papers from arXiv API
   -> ./data\03_domain_textbooks_papers\
2) Public HuggingFace semiconductor datasets & aitomatic/semikong GitHub docs
   -> ./data\04_sft_and_eval_datasets\
3) Summary JSON report
   -> ./data\04_sft_and_eval_datasets\_agent3_report.json
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

# Paths
BASE_DIR = Path(r".")
PAPERS_DIR = BASE_DIR / "data" / "03_domain_textbooks_papers"
DATASETS_DIR = BASE_DIR / "data" / "04_sft_and_eval_datasets"
SEMIKONG_DOCS_DIR = DATASETS_DIR / "aitomatic_semikong_docs"
REPORT_PATH = DATASETS_DIR / "_agent3_report.json"

USER_AGENT = "SemiLLM-Research-Downloader/1.0 (open-access academic & dataset collector)"
MAX_FILE_BYTES_SCIREPEVAL = 120 * 1024 * 1024  # 120 MB

# Target HuggingFace datasets
HF_DATASETS: list[dict[str, Any]] = [
    {"repo_id": "sitloboi2012/SemiKong-Training-Dataset", "max_file_bytes": None},
    {"repo_id": "pentagoniac/SemiKong_Training_Datset", "max_file_bytes": None},
    {"repo_id": "SamuelChien821/semikongbench-100", "max_file_bytes": None},
    {"repo_id": "mkychsu/semiconductor_small", "max_file_bytes": None},
    {"repo_id": "code5312/etch-ai-automation-data", "max_file_bytes": None},
    {
        "repo_id": "sitloboi2012/semiconductor_scirepeval_v1",
        "max_file_bytes": MAX_FILE_BYTES_SCIREPEVAL,
    },
]

# arXiv topic queries focused specifically on semiconductor manufacturing
ARXIV_TOPICS: list[dict[str, Any]] = [
    {
        "topic": "fdc_root_cause_diagnosis",
        "target_count": 4,
        "queries": [
            'all:"semiconductor manufacturing" AND (all:"fault detection" OR all:"root cause" OR all:"fault classification")',
            'all:"wafer fabrication" AND (all:"fault detection" OR all:"anomaly detection" OR all:"diagnosis")',
            'all:"semiconductor" AND all:"FDC" AND all:"fault"',
        ],
    },
    {
        "topic": "wafer_defect_analysis",
        "target_count": 4,
        "queries": [
            'all:"wafer map" AND all:"defect" AND (all:"classification" OR all:"recognition" OR all:"semiconductor")',
            'all:"wafer defect" AND (all:"deep learning" OR all:"inspection" OR all:"semiconductor manufacturing")',
        ],
    },
    {
        "topic": "plasma_etch_lithography_control",
        "target_count": 4,
        "queries": [
            'all:"plasma etching" AND (all:"semiconductor" OR all:"wafer") AND (all:"control" OR all:"virtual metrology" OR all:"monitoring" OR all:"machine learning")',
            'all:"lithography" AND all:"semiconductor" AND (all:"process control" OR all:"overlay" OR all:"hotspot" OR all:"OPC" OR all:"machine learning")',
            'all:"virtual metrology" AND all:"semiconductor manufacturing"',
        ],
    },
    {
        "topic": "llm_rag_semiconductor",
        "target_count": 3,
        "queries": [
            '(all:"large language model" OR all:"LLM" OR all:"retrieval-augmented") AND all:"semiconductor manufacturing"',
            'all:"SemiKong" OR (all:"LLM" AND all:"wafer" AND all:"semiconductor")',
            '(all:"large language model" OR all:"LLM") AND (all:"lithography" OR all:"wafer defect" OR all:"chip manufacturing" OR all:"fab")',
        ],
    },
]

# Relevance keywords (to avoid pure condensed-matter physics / quantum optics papers)
MFG_POSITIVE_TERMS = [
    "semiconductor manufacturing",
    "wafer",
    "fab",
    "fabrication",
    "lithography",
    "etching",
    "plasma etch",
    "virtual metrology",
    "fault detection",
    "root cause",
    "yield",
    "defect",
    "fdc",
    "run-to-run",
    "semikong",
    "hotspot",
    "opc",
    "photolithography",
    "cmp",
    "chemical mechanical",
    "deposition",
    "semiconductor process",
    "integrated circuit",
    "chip manufacturing",
    "metrology",
    "equipment",
]

PHYSICS_EXCLUDE_TERMS = [
    "topological insulator",
    "superconductor",
    "exciton",
    "quantum dot",
    "spin-orbit",
    "majorana",
    "bose-einstein",
    "dark matter",
    "gravitational wave",
    "black hole",
    "astrophys",
]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def slugify(text: str, max_len: int = 70) -> str:
    text = re.sub(r"\s+", " ", text).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text[:max_len].rstrip("_") or "paper"


def score_arxiv_entry(title: str, summary: str, topic: str) -> int:
    combined = f"{title} {summary}".lower()
    for bad in PHYSICS_EXCLUDE_TERMS:
        if bad in combined:
            return -100
    score = 0
    for term in MFG_POSITIVE_TERMS:
        if term in combined:
            score += 2
    title_l = title.lower()
    for term in [
        "semiconductor",
        "wafer",
        "lithography",
        "etch",
        "metrology",
        "fault",
        "defect",
        "semikong",
        "fab",
    ]:
        if term in title_l:
            score += 4

    # Topic-specific bonus
    if topic == "fdc_root_cause_diagnosis":
        for t in ["fault", "root cause", "fdc", "anomaly", "diagnosis"]:
            if t in combined:
                score += 3
    elif topic == "wafer_defect_analysis":
        for t in ["wafer map", "wafer defect", "defect pattern", "defect classification"]:
            if t in combined:
                score += 4
    elif topic == "plasma_etch_lithography_control":
        for t in ["plasma etch", "etching", "lithography", "virtual metrology", "process control", "overlay", "opc"]:
            if t in combined:
                score += 3
    elif topic == "llm_rag_semiconductor":
        for t in ["large language model", "llm", "retrieval", "rag", "semikong", "agent", "foundation model"]:
            if t in combined:
                score += 4
    return score


def query_arxiv(session: requests.Session, search_query: str, max_results: int = 15) -> list[dict[str, Any]]:
    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = session.get(url, params=params, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        id_text = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        # Extract arXiv ID like 2401.12345v1 -> base id 2401.12345
        m = re.search(r"arxiv\.org/abs/(.+)$", id_text)
        raw_id = m.group(1) if m else id_text.rsplit("/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", raw_id)
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns) or "")).strip()
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("title") == "pdf" and link.attrib.get("href"):
                pdf_url = link.attrib["href"]
                if not pdf_url.endswith(".pdf"):
                    pdf_url = pdf_url + ".pdf"
                break
        if base_id and title:
            entries.append(
                {
                    "base_id": base_id,
                    "raw_id": raw_id,
                    "title": title,
                    "summary": summary,
                    "published": published,
                    "authors": authors[:5],
                    "pdf_url": pdf_url,
                }
            )
    return entries


def verify_pdf_header(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        header = f.read(5)
    return header == b"%PDF-"


def download_file_stream(
    session: requests.Session,
    url: str,
    dest: Path,
    timeout: int = 120,
    max_retries: int = 3,
) -> tuple[int, str | None]:
    """
    Returns (http_status, error_message_or_None).
    Writes to a .part file and renames atomically on completion.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    last_status = 0
    last_err: str | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                last_status = resp.status_code
                if resp.status_code in (401, 403, 404):
                    return resp.status_code, f"HTTP {resp.status_code}"
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = f"HTTP {resp.status_code}"
                    time.sleep(2.5 * attempt)
                    continue
                resp.raise_for_status()
                with part.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)
                part.replace(dest)
                return resp.status_code, None
        except Exception as exc:
            last_err = str(exc)
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
            time.sleep(2.0 * attempt)
    return last_status, last_err or "download_failed"


def download_arxiv_papers(session: requests.Session) -> dict[str, Any]:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    print("=== [1/3] Querying arXiv API for semiconductor manufacturing papers ===")
    for topic_cfg in ARXIV_TOPICS:
        topic = topic_cfg["topic"]
        target_count = topic_cfg["target_count"]
        candidates: dict[str, dict[str, Any]] = {}

        for q in topic_cfg["queries"]:
            try:
                print(f"  Querying topic={topic}: {q[:90]}...")
                entries = query_arxiv(session, q, max_results=15)
                for e in entries:
                    bid = e["base_id"]
                    if bid in seen_ids:
                        continue
                    sc = score_arxiv_entry(e["title"], e["summary"], topic)
                    if sc >= 6:
                        e_copy = dict(e)
                        e_copy["topic"] = topic
                        e_copy["relevance_score"] = sc
                        if bid not in candidates or sc > candidates[bid]["relevance_score"]:
                            candidates[bid] = e_copy
                time.sleep(1.5)
            except Exception as exc:
                print(f"    [WARN] arXiv query failed: {exc}")
                time.sleep(2.0)

        ranked = sorted(
            candidates.values(),
            key=lambda x: (x["relevance_score"], x["published"]),
            reverse=True,
        )
        picked = 0
        for item in ranked:
            if picked >= target_count:
                break
            if item["base_id"] in seen_ids:
                continue
            seen_ids.add(item["base_id"])
            selected.append(item)
            picked += 1
        print(f"  -> Selected {picked}/{target_count} candidates for {topic}")

    results: list[dict[str, Any]] = []
    valid_count = 0
    failed_count = 0
    total_bytes = 0

    print(f"=== Downloading {len(selected)} arXiv PDFs into {PAPERS_DIR} ===")
    for idx, item in enumerate(selected, start=1):
        safe_id = item["base_id"].replace("/", "_")
        slug = slugify(item["title"], max_len=64)
        fname = f"{safe_id}_{slug}.pdf"
        dest = PAPERS_DIR / fname

        status = "ok"
        err_msg = None
        http_status = 200

        if dest.exists() and verify_pdf_header(dest):
            print(f"  [{idx}/{len(selected)}] Already valid: {fname}")
        else:
            print(f"  [{idx}/{len(selected)}] Downloading {item['base_id']}: {item['title'][:70]}")
            http_status, err_msg = download_file_stream(session, item["pdf_url"], dest, timeout=120)
            time.sleep(1.5)
            if err_msg is not None:
                status = "failed"
            elif not verify_pdf_header(dest):
                status = "invalid_pdf"
                err_msg = "Downloaded file does not start with %PDF-"
                try:
                    dest.unlink()
                except OSError:
                    pass

        is_valid = status == "ok" and verify_pdf_header(dest)
        size_bytes = dest.stat().st_size if is_valid else 0
        if is_valid:
            valid_count += 1
            total_bytes += size_bytes
        else:
            failed_count += 1

        results.append(
            {
                "arxiv_id": item["base_id"],
                "topic": item["topic"],
                "title": item["title"],
                "published": item["published"],
                "authors": item["authors"],
                "relevance_score": item["relevance_score"],
                "pdf_url": item["pdf_url"],
                "local_path": str(dest) if is_valid else None,
                "size_bytes": size_bytes,
                "valid_pdf": is_valid,
                "http_status": http_status,
                "status": status,
                "error": err_msg,
            }
        )

    # Save local manifest inside papers folder too
    manifest_path = PAPERS_DIR / "_arxiv_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "target_dir": str(PAPERS_DIR),
        "attempted_count": len(selected),
        "downloaded_valid_count": valid_count,
        "failed_count": failed_count,
        "total_bytes": total_bytes,
        "manifest_path": str(manifest_path),
        "papers": results,
    }


def list_hf_repo_tree(session: requests.Session, repo_id: str) -> tuple[int, list[dict[str, Any]], str | None]:
    """
    Lists all files recursively in a HuggingFace dataset repo using the Hub REST API.
    Returns (http_status, files, error).
    """
    files: list[dict[str, Any]] = []
    url: str | None = f"https://huggingface.co/api/datasets/{repo_id}/tree/main?recursive=true"
    last_status = 0

    while url:
        resp = session.get(url, timeout=30)
        last_status = resp.status_code
        if resp.status_code in (401, 403, 404):
            return resp.status_code, [], f"HTTP {resp.status_code}"
        if resp.status_code != 200:
            return resp.status_code, [], f"HTTP {resp.status_code}: {resp.text[:200]}"
        batch = resp.json()
        if isinstance(batch, list):
            for entry in batch:
                if entry.get("type") == "file":
                    size = entry.get("size")
                    if isinstance(entry.get("lfs"), dict) and entry["lfs"].get("size") is not None:
                        size = entry["lfs"]["size"]
                    files.append(
                        {
                            "path": entry["path"],
                            "size": int(size) if size is not None else 0,
                        }
                    )
        # Pagination via Link header
        next_url = None
        link_hdr = resp.headers.get("Link") or resp.headers.get("link")
        if link_hdr:
            for part in link_hdr.split(","):
                if 'rel="next"' in part:
                    m = re.search(r"<([^>]+)>", part)
                    if m:
                        next_url = m.group(1)
        url = next_url

    return last_status, files, None


def download_hf_datasets(session: requests.Session) -> tuple[list[dict[str, Any]], list[str]]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    login_required_repos: list[str] = []

    print("=== [2/3] Downloading HuggingFace semiconductor datasets ===")
    for cfg in HF_DATASETS:
        repo_id = cfg["repo_id"]
        max_file_bytes = cfg["max_file_bytes"]
        local_name = repo_id.replace("/", "__")
        repo_dir = DATASETS_DIR / local_name

        print(f"  Checking HF dataset: {repo_id}")
        meta_url = f"https://huggingface.co/api/datasets/{repo_id}"
        entry_report: dict[str, Any] = {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "local_dir": str(repo_dir),
            "status": "unknown",
            "gated": None,
            "http_status": None,
            "max_file_bytes": max_file_bytes,
            "file_count": 0,
            "total_bytes": 0,
            "downloaded_files": [],
            "skipped_files": [],
            "failed_files": [],
            "error": None,
        }

        try:
            meta_resp = session.get(meta_url, timeout=30)
            entry_report["http_status"] = meta_resp.status_code
            if meta_resp.status_code in (401, 403):
                entry_report["status"] = "login_required"
                entry_report["error"] = f"Metadata endpoint returned HTTP {meta_resp.status_code}"
                login_required_repos.append(repo_id)
                print(f"    -> login_required (HTTP {meta_resp.status_code})")
                reports.append(entry_report)
                continue
            if meta_resp.status_code == 404:
                entry_report["status"] = "not_found"
                entry_report["error"] = "Dataset not found (HTTP 404)"
                print("    -> not_found (HTTP 404)")
                reports.append(entry_report)
                continue
            meta_resp.raise_for_status()
            meta = meta_resp.json()
            entry_report["gated"] = meta.get("gated", False)
        except Exception as exc:
            entry_report["status"] = "error"
            entry_report["error"] = f"Metadata request failed: {exc}"
            print(f"    -> error: {exc}")
            reports.append(entry_report)
            continue

        # Fetch tree
        tree_status, files, tree_err = list_hf_repo_tree(session, repo_id)
        if tree_status in (401, 403):
            entry_report["status"] = "login_required"
            entry_report["http_status"] = tree_status
            entry_report["error"] = f"Tree endpoint returned HTTP {tree_status}"
            login_required_repos.append(repo_id)
            print(f"    -> login_required on tree (HTTP {tree_status})")
            reports.append(entry_report)
            continue
        if tree_err is not None:
            entry_report["status"] = "error"
            entry_report["http_status"] = tree_status
            entry_report["error"] = f"Tree listing failed: {tree_err}"
            print(f"    -> tree error: {tree_err}")
            reports.append(entry_report)
            continue

        print(f"    Found {len(files)} files (gated={entry_report['gated']})")
        repo_dir.mkdir(parents=True, exist_ok=True)

        hit_login_required = False
        for fobj in files:
            rel_path = fobj["path"]
            fsize = fobj["size"]

            if max_file_bytes is not None and fsize > max_file_bytes:
                entry_report["skipped_files"].append(
                    {
                        "path": rel_path,
                        "size_bytes": fsize,
                        "reason": f"exceeds_max_file_bytes ({max_file_bytes})",
                    }
                )
                print(f"    [SKIP >120MB] {rel_path} ({fsize / (1024 * 1024):.1f} MB)")
                continue

            dest = repo_dir / Path(rel_path)
            if dest.exists() and fsize > 0 and dest.stat().st_size == fsize:
                actual_sz = dest.stat().st_size
                entry_report["downloaded_files"].append(
                    {"path": str(dest), "rel_path": rel_path, "size_bytes": actual_sz}
                )
                entry_report["total_bytes"] += actual_sz
                continue

            quoted_rel = "/".join(urllib.parse.quote(p, safe="") for p in rel_path.split("/"))
            dl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quoted_rel}"
            st, err = download_file_stream(session, dl_url, dest, timeout=180)
            if st in (401, 403):
                hit_login_required = True
                entry_report["http_status"] = st
                entry_report["failed_files"].append(
                    {"path": rel_path, "http_status": st, "error": "login_required"}
                )
                print(f"    -> login_required (HTTP {st}) downloading {rel_path}")
                break
            elif err is not None:
                entry_report["failed_files"].append(
                    {"path": rel_path, "http_status": st, "error": err}
                )
                print(f"    [FAIL] {rel_path}: {err}")
            else:
                actual_sz = dest.stat().st_size if dest.exists() else 0
                entry_report["downloaded_files"].append(
                    {"path": str(dest), "rel_path": rel_path, "size_bytes": actual_sz}
                )
                entry_report["total_bytes"] += actual_sz
                print(f"    [OK] {rel_path} ({actual_sz:,} bytes)")

        entry_report["file_count"] = len(entry_report["downloaded_files"])
        if hit_login_required:
            entry_report["status"] = "login_required"
            entry_report["error"] = "One or more dataset files returned HTTP 401/403 (gated/login required)"
            if repo_id not in login_required_repos:
                login_required_repos.append(repo_id)
        elif entry_report["failed_files"] and entry_report["file_count"] == 0:
            entry_report["status"] = "error"
        elif entry_report["failed_files"]:
            entry_report["status"] = "partial"
        else:
            entry_report["status"] = "ok"

        reports.append(entry_report)

    return reports, login_required_repos


def download_github_semikong_docs(session: requests.Session) -> dict[str, Any]:
    print("=== [3/3] Fetching aitomatic/semikong GitHub docs/ontology/prompts ===")
    SEMIKONG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    repo_slug = "aitomatic/semikong"
    useful_exts = {".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".owl", ".ttl", ".csv", ".py", ".rst"}

    report: dict[str, Any] = {
        "repo": repo_slug,
        "url": f"https://github.com/{repo_slug}",
        "local_dir": str(SEMIKONG_DOCS_DIR),
        "status": "unknown",
        "method": None,
        "file_count": 0,
        "total_bytes": 0,
        "files": [],
        "error": None,
    }

    # Try GitHub API first
    try:
        r_repo = session.get(f"https://api.github.com/repos/{repo_slug}", timeout=30)
        if r_repo.status_code == 200:
            default_branch = r_repo.json().get("default_branch", "main")
            r_tree = session.get(
                f"https://api.github.com/repos/{repo_slug}/git/trees/{default_branch}?recursive=1",
                timeout=30,
            )
            if r_tree.status_code == 200:
                tree = r_tree.json().get("tree", [])
                report["method"] = "github_api"
                for node in tree:
                    if node.get("type") != "blob":
                        continue
                    rel_path = node["path"]
                    size = node.get("size", 0)
                    ext = Path(rel_path).suffix.lower()
                    name_l = Path(rel_path).name.lower()
                    if size > 10 * 1024 * 1024:
                        continue
                    if ext not in useful_exts and "readme" not in name_l and "license" not in name_l:
                        continue
                    quoted_rel = "/".join(urllib.parse.quote(p, safe="") for p in rel_path.split("/"))
                    raw_url = f"https://raw.githubusercontent.com/{repo_slug}/{default_branch}/{quoted_rel}"
                    dest = SEMIKONG_DOCS_DIR / Path(rel_path)
                    st, err = download_file_stream(session, raw_url, dest, timeout=60)
                    if err is None and dest.exists():
                        sz = dest.stat().st_size
                        report["files"].append({"path": str(dest), "rel_path": rel_path, "size_bytes": sz})
                        report["total_bytes"] += sz
                        print(f"  [OK] {rel_path} ({sz:,} bytes)")
                report["file_count"] = len(report["files"])
                report["status"] = "ok" if report["file_count"] > 0 else "empty"
                return report
    except Exception as exc:
        print(f"  [WARN] GitHub API failed, trying archive zip fallback: {exc}")

    # Fallback: download zip archive directly from GitHub
    for branch in ("main", "master"):
        zip_url = f"https://github.com/{repo_slug}/archive/refs/heads/{branch}.zip"
        try:
            resp = session.get(zip_url, timeout=60)
            if resp.status_code == 200:
                report["method"] = f"zip_fallback_{branch}"
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    for info in zf.infolist():
                        if info.is_dir() or info.file_size > 10 * 1024 * 1024:
                            continue
                        parts = Path(info.filename).parts
                        if len(parts) < 2:
                            continue
                        rel_path = Path(*parts[1:])
                        ext = rel_path.suffix.lower()
                        name_l = rel_path.name.lower()
                        if ext not in useful_exts and "readme" not in name_l and "license" not in name_l:
                            continue
                        dest = SEMIKONG_DOCS_DIR / rel_path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        data = zf.read(info)
                        dest.write_bytes(data)
                        report["files"].append(
                            {"path": str(dest), "rel_path": str(rel_path).replace("\\", "/"), "size_bytes": len(data)}
                        )
                        report["total_bytes"] += len(data)
                        print(f"  [OK zip] {rel_path} ({len(data):,} bytes)")
                report["file_count"] = len(report["files"])
                report["status"] = "ok" if report["file_count"] > 0 else "empty"
                return report
        except Exception as exc:
            report["error"] = str(exc)

    report["status"] = "error"
    if not report["error"]:
        report["error"] = "Failed to fetch repository via GitHub API and zip fallback"
    return report


def main() -> None:
    session = make_session()
    started_at = datetime.now(timezone.utc).isoformat()

    arxiv_report = download_arxiv_papers(session)
    hf_reports, login_required_repos = download_hf_datasets(session)
    gh_report = download_github_semikong_docs(session)

    hf_total_files = sum(r["file_count"] for r in hf_reports)
    hf_total_bytes = sum(r["total_bytes"] for r in hf_reports)

    full_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_at,
        "arxiv_papers": arxiv_report,
        "huggingface_datasets": {
            "target_dir": str(DATASETS_DIR),
            "dataset_count": len(hf_reports),
            "total_files": hf_total_files,
            "total_bytes": hf_total_bytes,
            "login_required_repos": login_required_repos,
            "datasets": hf_reports,
        },
        "github_semikong_docs": gh_report,
        "overall_summary": {
            "papers_valid_pdf_count": arxiv_report["downloaded_valid_count"],
            "papers_total_bytes": arxiv_report["total_bytes"],
            "hf_files_count": hf_total_files,
            "hf_total_bytes": hf_total_bytes,
            "github_docs_files_count": gh_report["file_count"],
            "github_docs_total_bytes": gh_report["total_bytes"],
            "login_required_repos": login_required_repos,
        },
    }

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Report saved to {REPORT_PATH} ===")
    print(json.dumps(full_report["overall_summary"], indent=2))


if __name__ == "__main__":
    main()
