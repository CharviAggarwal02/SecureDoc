"""SecureDoc Streamlit entrypoint and Overview page."""

from __future__ import annotations

import streamlit as st

from core.exceptions import SecureDocError
from storage.qdrant_client import check_qdrant_health
from ui.components.container import get_app_container
from ui.components.session import render_sidebar_context

st.set_page_config(
    page_title="SecureDoc — Enterprise AI Assistant",
    page_icon="🛡️",
    layout="wide",
)


def render_overview_page() -> None:
    container = get_app_container()
    user_ctx = render_sidebar_context()

    st.title("SecureDoc — Enterprise Document Intelligence")
    st.caption(
        "Grounded hybrid RAG (768-D dense + sparse lexical vectors in Qdrant) with strict tenant isolation."
    )

    health = check_qdrant_health(container.qdrant_client, container.settings)
    if not health["connected"]:
        st.error(
            "Qdrant vector database is currently unreachable. Start Qdrant (`docker compose up -d`) "
            "and run collection setup (`python -m storage.qdrant_client setup`)."
        )
    elif not health["collection_exists"]:
        st.warning(
            f"Qdrant is connected, but collection `{health['collection']}` is not initialized yet. "
            "Run `python -m storage.qdrant_client setup` or initialize it on the Admin page."
        )

    try:
        metrics = container.document_service.get_dashboard_metrics(user_context=user_ctx)
        docs = container.document_service.list_documents(user_context=user_ctx)
        convs = container.chat_service.list_conversations(user_context=user_ctx, limit=5)
    except SecureDocError as exc:
        st.error(exc.user_message)
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", metrics["total"])
    c2.metric("Indexed", metrics["indexed"])
    c3.metric("Processing", metrics["processing"])
    c4.metric("Failed", metrics["failed"])

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Recent Uploads")
        if not docs:
            st.info("No documents uploaded yet for this workspace. Go to Document Library to upload.")
        else:
            for doc in docs[:8]:
                status_badge = doc.status.value.upper()
                st.markdown(
                    f"- **{doc.title or doc.filename}** (`{doc.file_type.upper()}`) — "
                    f"`{status_badge}` | {doc.chunk_count} chunks | {doc.created_at:%Y-%m-%d %H:%M}"
                )

    with right:
        st.subheader("Recent Conversations")
        if not convs:
            st.info("No conversations yet. Open Enterprise Chat to ask a question.")
        else:
            for conv in convs:
                st.markdown(
                    f"- **{conv.title}** — updated `{conv.updated_at:%Y-%m-%d %H:%M}`"
                )


overview_page = st.Page(render_overview_page, title="Overview", icon="🏠", default=True)
library_page = st.Page(
    "ui/pages/1_Document_Library.py", title="Document Library & Upload", icon="📚"
)
chat_page = st.Page("ui/pages/2_Chat.py", title="Enterprise Chat", icon="💬")
admin_page = st.Page("ui/pages/3_Admin.py", title="Admin & Diagnostics", icon="⚙️")

pg = st.navigation([overview_page, library_page, chat_page, admin_page])
pg.run()
