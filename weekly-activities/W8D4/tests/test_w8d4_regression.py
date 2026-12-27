"""Regression, validation, security, and dependency checks for W8D4 quality audit."""

from __future__ import annotations

import importlib
import json

from fastapi.testclient import TestClient

from W8D3.src.api import HealthResponse, QueryResponse, create_app
from W8D3.src.config import W8D3Settings
from W8D3.src.haystack_rag import HaystackRetrievalService
from W8D4.src.audit_runner import (
    WEEKLY_ACTIVITIES_ROOT,
    run_full_w8d4_audit,
    scan_for_secrets,
    validate_documentation_completeness,
    validate_w8_processed_artifacts,
)


def test_w8_dependency_and_module_imports() -> None:
    """Confirm critical approved stack and W8D1-W8D4 modules import cleanly."""
    for mod in (
        "haystack",
        "chromadb",
        "langchain",
        "ragas",
        "fastapi",
        "streamlit",
        "W8D1.src.api",
        "W8D2.src.ragas_evaluator",
        "W8D3.src.haystack_rag",
        "W8D4.src.audit_runner",
    ):
        assert importlib.import_module(mod) is not None


def test_w8_data_invariants_and_zero_leakage() -> None:
    """Verify preserved W8D1 monitoring, W8D2 disjointness + NaN preservation, and W8D3 metrics."""
    info = validate_w8_processed_artifacts(WEEKLY_ACTIVITIES_ROOT)
    assert info["w8d1_queries_verified"] == 4
    assert info["w8d2_disjoint_verified"] is True
    assert info["w8d2_baseline_nan_preserved"] == 1
    assert info["w8d3_bm25_mrr"] == 1.0
    assert info["w8d3_dense_mrr"] == 1.0


def test_w8_documentation_and_secret_hygiene() -> None:
    """Verify required deliverables exist and zero credential patterns appear across W8D1-W8D4."""
    assert validate_documentation_completeness(WEEKLY_ACTIVITIES_ROOT) == {}
    day_dirs = [WEEKLY_ACTIVITIES_ROOT / d for d in ("W8D1", "W8D2", "W8D3", "W8D4")]
    assert scan_for_secrets(day_dirs) == []


def test_w8d3_pydantic_response_contracts_verified() -> None:
    """Confirm W8D4 typing hardening added valid HealthResponse and QueryResponse schemas to W8D3."""
    h = HealthResponse(
        status="degraded_unindexed",
        version="1.0.0",
        indexed_pdfs=0,
        chunk_count=0,
        ollama_reachable=False,
        railway_port_env="8000",
    )
    assert h.status == "degraded_unindexed"
    assert "retrieved_passages" in QueryResponse.model_fields

    app = create_app(
        service=HaystackRetrievalService(settings=W8D3Settings()),
        auto_index_default=False,
    )
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "railway_port_env" in resp.json()


def test_full_w8d4_audit_passes() -> None:
    """Run complete W8D4 automated Ruff, schema, doc, and security audit end-to-end."""
    report = run_full_w8d4_audit(WEEKLY_ACTIVITIES_ROOT)
    assert report["overall_status"] == "PASS", json.dumps(report, indent=2)
