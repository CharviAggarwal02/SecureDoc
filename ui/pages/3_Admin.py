"""Streamlit Page: Admin & Diagnostics."""

from __future__ import annotations

import streamlit as st

from core.exceptions import SecureDocError
from ui.components.container import get_app_container
from ui.components.session import render_sidebar_context

container = get_app_container()
user_ctx = render_sidebar_context()

st.title("Admin & Diagnostics")

try:
    diag = container.feedback_service.get_diagnostics(user_context=user_ctx)
except SecureDocError as exc:
    st.error(exc.user_message)
    st.stop()

qdrant = diag["qdrant"]
emb = diag["embedding"]
llm = diag["llm"]
fb = diag["feedback_summary"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Qdrant Status", "Connected" if qdrant["connected"] else "Unreachable")
c2.metric("Indexed Points", qdrant["points_count"])
c3.metric("Dense Dimension", emb["dimension"])
c4.metric("Qdrant Latency", f"{qdrant['latency_ms']} ms")

if st.button("Initialize / Verify Qdrant Collection"):
    try:
        setup_res = container.feedback_service.initialize_qdrant_collection(user_context=user_ctx)
        st.success(f"Collection verified: {setup_res}")
        st.rerun()
    except SecureDocError as exc:
        st.error(exc.user_message)

st.divider()
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Vector & Embedding Configuration")
    st.json(
        {
            "collection": qdrant["collection"],
            "collection_exists": qdrant["collection_exists"],
            "sparse_enabled": qdrant["sparse_enabled"],
            **emb,
        }
    )
with col_b:
    st.subheader("Generation & Feedback Summary")
    st.json({"llm": llm, "feedback": fb})

st.divider()
st.subheader("Failed Ingestion Jobs")
failed_jobs = diag["failed_jobs"]
if not failed_jobs:
    st.success("No failed ingestion jobs.")
else:
    for job in failed_jobs:
        j_col1, j_col2 = st.columns([4, 1])
        j_col1.error(
            f"Job `{job.job_id}` | Document `{job.document_id}` | "
            f"Stage: `{job.stage.value}` | Error: {job.error_message}"
        )
        if j_col2.button("Retry", key=f"retry_{job.job_id}"):
            try:
                container.ingestion_service.retry_failed_job(job.job_id, user_context=user_ctx)
                st.success("Retry completed.")
                st.rerun()
            except SecureDocError as exc:
                st.error(exc.user_message)

st.subheader("Recent Ingestion Jobs")
if diag["jobs"]:
    st.dataframe(
        [
            {
                "job_id": j.job_id,
                "document_id": j.document_id,
                "stage": j.stage.value,
                "status": j.status,
                "chunks": j.chunk_count,
                "tokens": j.token_count,
                "duration_ms": j.duration_ms,
                "updated_at": j.updated_at.isoformat(),
            }
            for j in diag["jobs"]
        ],
        use_container_width=True,
    )
else:
    st.info("No ingestion jobs recorded yet.")

st.subheader("Recent Audit Events")
if diag["audit_events"]:
    st.dataframe(
        [
            {
                "timestamp": ev.created_at.isoformat(),
                "user_id": ev.user_id,
                "action": ev.action,
                "resource_type": ev.resource_type,
                "resource_id": ev.resource_id,
                "outcome": ev.outcome,
            }
            for ev in diag["audit_events"]
        ],
        use_container_width=True,
    )
else:
    st.info("No audit events recorded yet.")
