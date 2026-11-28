"""Streamlit Page: Upload Documents & Document Library."""

from __future__ import annotations

import streamlit as st

from core.exceptions import SecureDocError
from core.schemas.document import DocumentStatus
from ui.components.container import get_app_container
from ui.components.session import render_sidebar_context

container = get_app_container()
user_ctx = render_sidebar_context()

st.title("Upload & Document Library")

upload_tab, library_tab = st.tabs(["Upload Documents", "Document Library"])

with upload_tab:
    st.subheader("Upload Enterprise Documents")
    st.caption(
        f"Supported formats: PDF, DOCX, TXT, Markdown | Max size: {container.settings.max_upload_size_mb} MB"
    )

    with st.form("upload_documents_form", clear_on_submit=True):
        uploaded_files = st.file_uploader(
            "Select one or more documents",
            type=["pdf", "docx", "txt", "md", "markdown"],
            accept_multiple_files=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            title_input = st.text_input("Optional Title (for single upload)")
            category_input = st.text_input("Category (e.g., HR, Security, Legal)")
            department_input = st.text_input("Department")
        with col2:
            tags_input = st.text_input("Tags (comma-separated)")
            groups_input = st.text_input(
                "Access Groups (comma-separated)",
                value="general",
                help="Restricts retrieval to users belonging to at least one listed group.",
            )
            duplicate_policy = st.selectbox(
                "Duplicate Checksum Policy",
                options=["return_existing", "new_version", "reject"],
                index=0,
            )

        submitted = st.form_submit_button("Upload & Index", type="primary")

    if submitted:
        if not uploaded_files:
            st.warning("Please select at least one file to upload.")
        else:
            tags = [t.strip() for t in tags_input.split(",") if t.strip()]
            groups = [g.strip() for g in groups_input.split(",") if g.strip()] or ["general"]
            progress = st.progress(0.0, text="Starting upload...")

            for idx, uf in enumerate(uploaded_files, start=1):
                try:
                    file_bytes = uf.getvalue()
                    res = container.document_service.upload_document(
                        filename=uf.name,
                        content=file_bytes,
                        user_context=user_ctx,
                        title=title_input if len(uploaded_files) == 1 and title_input else None,
                        category=category_input or None,
                        department=department_input or None,
                        tags=tags,
                        access_groups=groups,
                        duplicate_policy=duplicate_policy,  # type: ignore[arg-type]
                    )
                    if res.duplicate:
                        st.info(
                            f"**{uf.name}**: Duplicate detected — linked existing document "
                            f"`{res.document.document_id}` (v{res.document.version})."
                        )
                    else:
                        st.success(
                            f"**{uf.name}**: Indexed `{res.chunk_count}` chunks "
                            f"(v{res.document.version})."
                        )
                        if res.warnings:
                            st.warning(f"Warnings for {uf.name}: {'; '.join(res.warnings)}")
                except SecureDocError as exc:
                    st.error(f"**{uf.name}**: {exc.user_message}")
                except Exception:
                    st.error(f"**{uf.name}**: Unexpected error during upload.")

                progress.progress(idx / len(uploaded_files), text=f"Processed {idx}/{len(uploaded_files)}")

with library_tab:
    st.subheader("Managed Knowledge Base")

    f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
    search_q = f1.text_input("Search filename or title")
    type_filter = f2.selectbox("File Type", options=["All", "pdf", "docx", "txt", "md"])
    status_filter = f3.selectbox(
        "Status",
        options=["All", "indexed", "processing", "failed", "uploaded"],
    )
    cat_filter = f4.text_input("Category filter")
    dept_filter = f5.text_input("Department filter")

    try:
        docs = container.document_service.list_documents(
            user_context=user_ctx,
            search=search_q or None,
            file_type=None if type_filter == "All" else type_filter,
            category=cat_filter or None,
            department=dept_filter or None,
            status=None if status_filter == "All" else DocumentStatus(status_filter),
        )
    except SecureDocError as exc:
        st.error(exc.user_message)
        docs = []

    if not docs:
        st.info("No matching documents found.")
    else:
        for doc in docs:
            header = (
                f"{doc.title or doc.filename} | `{doc.file_type.upper()}` | "
                f"**{doc.status.value.upper()}** | v{doc.version} | {doc.chunk_count} chunks"
            )
            with st.expander(header, expanded=False):
                m1, m2, m3 = st.columns(3)
                m1.write(f"**Document ID:** `{doc.document_id}`")
                m1.write(f"**Filename:** {doc.filename}")
                m1.write(f"**Uploaded:** {doc.created_at:%Y-%m-%d %H:%M UTC}")

                m2.write(f"**Category:** {doc.category or '—'}")
                m2.write(f"**Department:** {doc.department or '—'}")
                m2.write(f"**Access Groups:** `{', '.join(doc.access_groups)}`")

                m3.write(f"**Size:** {doc.file_size:,} bytes")
                m3.write(f"**Checksum:** `{doc.checksum[:12]}...`")
                m3.write(f"**Tags:** {', '.join(doc.tags) if doc.tags else '—'}")

                if doc.error_message:
                    st.error(f"Processing error: {doc.error_message}")

                b1, b2, b3 = st.columns(3)
                if b1.button("Re-index", key=f"reindex_{doc.document_id}"):
                    try:
                        updated = container.document_service.reindex_document(
                            doc.document_id, user_context=user_ctx
                        )
                        st.success(f"Re-indexed `{updated.chunk_count}` chunks.")
                        st.rerun()
                    except SecureDocError as exc:
                        st.error(exc.user_message)

                if b2.button("Inspect Chunks", key=f"chunks_{doc.document_id}"):
                    st.session_state[f"show_chunks_{doc.document_id}"] = not st.session_state.get(
                        f"show_chunks_{doc.document_id}", False
                    )

                confirm_key = f"confirm_delete_{doc.document_id}"
                if b3.button("Delete", key=f"del_{doc.document_id}"):
                    st.session_state[confirm_key] = True

                if st.session_state.get(confirm_key):
                    st.warning("Confirm permanent deletion of this document and its Qdrant vectors?")
                    c_yes, c_no = st.columns(2)
                    if c_yes.button("Confirm Delete", key=f"yes_del_{doc.document_id}", type="primary"):
                        try:
                            container.document_service.delete_document(
                                doc.document_id, user_context=user_ctx
                            )
                            st.session_state.pop(confirm_key, None)
                            st.success("Document and vectors deleted.")
                            st.rerun()
                        except SecureDocError as exc:
                            st.error(exc.user_message)
                    if c_no.button("Cancel", key=f"no_del_{doc.document_id}"):
                        st.session_state.pop(confirm_key, None)
                        st.rerun()

                if st.session_state.get(f"show_chunks_{doc.document_id}"):
                    try:
                        chunks = container.document_service.get_document_chunks(
                            doc.document_id, user_context=user_ctx
                        )
                        if not chunks:
                            st.info("No indexed chunks found in Qdrant for this document.")
                        else:
                            for ch in chunks[:25]:
                                st.caption(
                                    f"Chunk #{ch.get('chunk_index')} | Page: {ch.get('page_number')} | "
                                    f"Section: {ch.get('section_title') or '—'} | "
                                    f"Tokens: {ch.get('token_count')}"
                                )
                                st.code(ch.get("text", ""), language="markdown")
                    except SecureDocError as exc:
                        st.error(exc.user_message)
