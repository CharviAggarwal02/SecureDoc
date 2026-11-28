"""Conversation and grounded Q&A service with fresh per-turn retrieval."""

from __future__ import annotations

from config.logging import correlation_context
from config.settings import Settings
from core.exceptions import DocumentNotFoundError, ValidationError
from core.schemas.answer import (
    AnswerResponse,
    ChatMessage,
    Conversation,
    MessageRole,
)
from core.schemas.document import UserContext
from core.schemas.retrieval import RetrievalFilter, RetrievalResult
from core.security import validate_user_context
from generation.answer_service import AnswerService
from retrieval.query_preprocessor import contextualize_query
from services.retrieval_service import RetrievalService
from storage.repositories.conversation_repo import ConversationRepository


class ChatService:
    """Manages conversations, follow-up query resolution, fresh retrieval, and cited answers."""

    def __init__(
        self,
        *,
        settings: Settings,
        conversation_repo: ConversationRepository,
        retrieval_service: RetrievalService,
        answer_service: AnswerService,
    ) -> None:
        self.settings = settings
        self.conversation_repo = conversation_repo
        self.retrieval_service = retrieval_service
        self.answer_service = answer_service

    def create_conversation(
        self, *, user_context: UserContext, title: str = "New Conversation"
    ) -> Conversation:
        validate_user_context(user_context)
        conv = Conversation(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            title=title.strip() or "New Conversation",
        )
        return self.conversation_repo.save_conversation(conv)

    def list_conversations(
        self, *, user_context: UserContext, limit: int = 50
    ) -> list[Conversation]:
        validate_user_context(user_context)
        return self.conversation_repo.list_conversations(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            limit=limit,
        )

    def rename_conversation(
        self, *, conversation_id: str, title: str, user_context: UserContext
    ) -> bool:
        validate_user_context(user_context)
        if not title.strip():
            raise ValidationError("Conversation title cannot be empty.")
        return self.conversation_repo.rename_conversation(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            conversation_id=conversation_id,
            title=title,
        )

    def get_conversation(
        self, *, conversation_id: str, user_context: UserContext
    ) -> tuple[Conversation, list[ChatMessage]]:
        validate_user_context(user_context)
        conv = self.conversation_repo.get_conversation(
            tenant_id=user_context.tenant_id,
            user_id=user_context.user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise DocumentNotFoundError(
                f"Conversation {conversation_id} not found.",
                user_message="Conversation was not found.",
            )
        messages = self.conversation_repo.get_messages(conversation_id=conversation_id)
        return conv, messages

    def ask(
        self,
        *,
        conversation_id: str,
        question: str,
        user_context: UserContext,
        filters: RetrievalFilter | None = None,
    ) -> tuple[AnswerResponse, RetrievalResult, ChatMessage]:
        validate_user_context(user_context)
        clean_question = question.strip()
        if not clean_question:
            raise ValidationError("Question cannot be empty.")

        conv, _ = self.get_conversation(
            conversation_id=conversation_id, user_context=user_context
        )

        with correlation_context(
            tenant_id=user_context.tenant_id,
            conversation_id=conversation_id,
        ):
            recent_history = self.conversation_repo.get_messages(
                conversation_id=conversation_id,
                limit=self.settings.conversation_history_limit,
            )

            standalone_query = contextualize_query(clean_question, recent_history)

            # Always execute fresh retrieval for the current question with current ACLs
            retrieval_result = self.retrieval_service.search(
                query=standalone_query,
                user_context=user_context,
                filters=filters,
            )

            user_msg = ChatMessage(
                conversation_id=conversation_id,
                role=MessageRole.USER,
                content=clean_question,
            )
            self.conversation_repo.add_message(user_msg)

            answer_resp = self.answer_service.generate_answer(
                question=clean_question,
                retrieval_result=retrieval_result,
                conversation_history=recent_history,
            )

            assistant_msg = ChatMessage(
                conversation_id=conversation_id,
                role=MessageRole.ASSISTANT,
                content=answer_resp.answer,
                citations=answer_resp.citations,
                insufficient_evidence=answer_resp.insufficient_evidence,
                evidence_status=answer_resp.evidence_status,
            )
            self.conversation_repo.add_message(assistant_msg)

            if conv.title == "New Conversation":
                auto_title = clean_question[:60].strip()
                if len(clean_question) > 60:
                    auto_title += "..."
                self.conversation_repo.rename_conversation(
                    tenant_id=user_context.tenant_id,
                    user_id=user_context.user_id,
                    conversation_id=conversation_id,
                    title=auto_title,
                )

            return answer_resp, retrieval_result, assistant_msg
