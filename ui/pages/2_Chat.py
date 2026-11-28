"""Streamlit Page: Enterprise Chat with Grounded Citations & Retrieval Inspection."""

from __future__ import annotations

import streamlit as st

from core.exceptions import SecureDocError
from core.schemas.answer import FeedbackRating, MessageRole
from core.schemas.retrieval import RetrievalFilter
from ui.components.container import get_app_container
from ui.components.session import render_citations, render_sidebar_context

container = get_app_container()
user_ctx = render_sidebar_context()

st.title("Enterprise Chat")

# Sidebar conversation & scope controls
with st.sidebar:
    st.divider()
    st.subheader("Conversations")
    if st.button("New Conversation", use_container_width=True, type="primary"):
        conv = container.chat_service.create_conversation(user_context=user_ctx)
        st.session_state["active_conversation_id"] = conv.conversation_id
        st.session_state.pop("last_retrieval_debug", None)
        st.rerun()

    conversations = container.chat_service.list_conversations(user_context=user_ctx, limit=30)
    if not conversations:
        conv = container.chat_service.create_conversation(user_context=user_ctx)
        conversations = [conv]

    conv_ids = [c.conversation_id for c in conversations]
    active_id = st.session_state.get("active_conversation_id")
    if active_id not in conv_ids:
        active_id = conv_ids[0]
        st.session_state["active_conversation_id"] = active_id

    conv_map = {c.conversation_id: c for c in conversations}
    selected_conv_id = st.selectbox(
        "Select Conversation",
        options=conv_ids,
        index=conv_ids.index(active_id),
        format_func=lambda cid: conv_map[cid].title,
    )
    st.session_state["active_conversation_id"] = selected_conv_id

    with st.form("rename_conv_form"):
        new_title = st.text_input("Rename Conversation", value=conv_map[selected_conv_id].title)
        if st.form_submit_button("Save Title"):
            try:
                container.chat_service.rename_conversation(
                    conversation_id=selected_conv_id,
                    title=new_title,
                    user_context=user_ctx,
                )
                st.rerun()
            except SecureDocError as exc:
                st.error(exc.user_message)

    st.divider()
    st.subheader("Retrieval Scope Filters")
    available_docs = container.document_service.list_documents(user_context=user_ctx)
    doc_options = {d.document_id: f"{d.title or d.filename} ({d.file_type})" for d in available_docs}
    selected_doc_ids = st.multiselect(
        "Filter by Documents",
        options=list(doc_options.keys()),
        format_func=lambda did: doc_options[did],
    )
    categories = sorted({d.category for d in available_docs if d.category})
    selected_categories = st.multiselect("Filter by Categories", options=categories)

# Load active conversation messages
try:
    active_conv, messages = container.chat_service.get_conversation(
        conversation_id=selected_conv_id,
        user_context=user_ctx,
    )
except SecureDocError as exc:
    st.error(exc.user_message)
    st.stop()

st.caption(f"Conversation: **{active_conv.title}**")

for msg in messages:
    with st.chat_message(msg.role.value):
        if msg.role == MessageRole.ASSISTANT and msg.insufficient_evidence:
            st.warning("Insufficient Evidence: the retrieved documents do not establish a complete answer.")
        st.markdown(msg.content)

        if msg.role == MessageRole.ASSISTANT:
            render_citations(msg.citations, key_prefix=msg.message_id)

            fb_cols = st.columns([1, 1, 6])
            if fb_cols[0].button("👍", key=f"up_{msg.message_id}", help="Helpful grounded answer"):
                container.feedback_service.submit_feedback(
                    conversation_id=selected_conv_id,
                    message_id=msg.message_id,
                    rating=FeedbackRating.UP,
                    user_context=user_ctx,
                )
                st.toast("Feedback recorded (helpful).")
            if fb_cols[1].button("👎", key=f"down_{msg.message_id}", help="Needs improvement"):
                container.feedback_service.submit_feedback(
                    conversation_id=selected_conv_id,
                    message_id=msg.message_id,
                    rating=FeedbackRating.DOWN,
                    user_context=user_ctx,
                )
                st.toast("Feedback recorded (needs improvement).")

# Expandable retrieval inspection for latest query
last_debug = st.session_state.get("last_retrieval_debug")
if last_debug and last_debug.get("conversation_id") == selected_conv_id:
    with st.expander("Inspect Retrieved Evidence & Hybrid Search Metrics", expanded=False):
        st.caption(
            f"Dense candidates: {last_debug['dense_candidates']} ({last_debug['dense_ms']} ms) | "
            f"Sparse candidates: {last_debug['sparse_candidates']} ({last_debug['sparse_ms']} ms) | "
            f"Fused: {last_debug['fused_candidates']} | Total: {last_debug['total_ms']} ms"
        )
        for item in last_debug["chunks"]:
            st.markdown(
                f"**{item['filename']}** (Page {item['page_number'] or 'N/A'}, "
                f"Section: {item['section_title'] or 'N/A'}) — "
                f"RRF: `{item['rrf_score']}` | Dense: `{item['dense_score']}` | Sparse: `{item['sparse_score']}`"
            )
            st.code(item["text"], language="text")

prompt = st.chat_input("Ask a question grounded in your organization's documents...")
if prompt:
    filters = RetrievalFilter(
        document_ids=selected_doc_ids or None,
        categories=selected_categories or None,
    )
    try:
        answer_resp, retrieval_res, _assistant_msg = container.chat_service.ask(
            conversation_id=selected_conv_id,
            question=prompt,
            user_context=user_ctx,
            filters=filters,
        )
        st.session_state["last_retrieval_debug"] = {
            "conversation_id": selected_conv_id,
            "dense_candidates": retrieval_res.dense_candidate_count,
            "sparse_candidates": retrieval_res.sparse_candidate_count,
            "fused_candidates": retrieval_res.fused_candidate_count,
            "dense_ms": retrieval_res.dense_latency_ms,
            "sparse_ms": retrieval_res.sparse_latency_ms,
            "total_ms": retrieval_res.total_latency_ms,
            "chunks": [
                {
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "section_title": c.section_title,
                    "rrf_score": c.rrf_score,
                    "dense_score": round(c.dense_score, 4) if c.dense_score is not None else None,
                    "sparse_score": round(c.sparse_score, 4) if c.sparse_score is not None else None,
                    "text": c.text,
                }
                for c in retrieval_res.chunks
            ],
        }
        st.rerun()
    except SecureDocError as exc:
        st.error(exc.user_message)
    except Exception:
        st.error("An error occurred while generating the answer.")
