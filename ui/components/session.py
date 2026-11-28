"""Prototype user context helper and reusable citation UI components."""

from __future__ import annotations

import streamlit as st

from core.schemas.answer import Citation
from core.schemas.document import Role, UserContext

# Predefined server-side prototype personas (never trust arbitrary browser-typed IDs)
_PROTOTYPE_PROFILES: dict[str, UserContext] = {
    "Workspace Admin (acme-corp)": UserContext(
        user_id="user-admin-01",
        tenant_id="acme-corp",
        roles=[Role.WORKSPACE_ADMIN],
        access_groups=["general", "hr", "engineering", "security"],
        display_name="Alice Admin",
    ),
    "Standard User - HR (acme-corp)": UserContext(
        user_id="user-hr-01",
        tenant_id="acme-corp",
        roles=[Role.STANDARD_USER],
        access_groups=["general", "hr"],
        display_name="Hannah HR",
    ),
    "Read-Only User (acme-corp)": UserContext(
        user_id="user-ro-01",
        tenant_id="acme-corp",
        roles=[Role.READ_ONLY],
        access_groups=["general"],
        display_name="Bob Reader",
    ),
}


def get_current_user_context() -> UserContext:
    """Return active server-mapped prototype UserContext."""
    profile_key = st.session_state.get("prototype_profile", "Workspace Admin (acme-corp)")
    return _PROTOTYPE_PROFILES.get(profile_key, next(iter(_PROTOTYPE_PROFILES.values())))


def render_sidebar_context() -> UserContext:
    """Render sidebar prototype workspace context indicator."""
    with st.sidebar:
        st.caption("Prototype Workspace Context")
        selected = st.selectbox(
            "Active Profile (Dev Prototype)",
            options=list(_PROTOTYPE_PROFILES.keys()),
            key="prototype_profile",
            help="Predefined server-side profiles for local RBAC testing; replace with SSO in production.",
        )
        ctx = _PROTOTYPE_PROFILES[selected]
        st.caption(
            f"Tenant: `{ctx.tenant_id}` | Role: `{ctx.roles[0].value}`\n"
            f"Groups: `{', '.join(ctx.access_groups)}`"
        )
    return ctx


def render_citations(citations: list[Citation], *, key_prefix: str) -> None:
    """Render clickable source citation cards showing document, page, section, and excerpt."""
    if not citations:
        return
    st.markdown("**Sources**")
    for idx, cit in enumerate(citations, start=1):
        page_label = f"Page {cit.page_number}" if cit.page_number is not None else "Page N/A"
        section_label = f" | {cit.section_title}" if cit.section_title else ""
        label = f"[{idx}] {cit.filename} ({page_label}{section_label})"
        with st.expander(label, expanded=False):
            st.caption(
                f"Document ID: `{cit.document_id}` | Chunk ID: `{cit.chunk_id}`"
                + (f" | Score: `{cit.score:.4f}`" if cit.score is not None else "")
            )
            st.write(cit.excerpt or "Excerpt unavailable.")
