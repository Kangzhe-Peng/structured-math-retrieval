"""Stateless retrieval focus projection; no learner/session persistence."""

from __future__ import annotations

from structured_math_retrieval.textbook_search.models import ContextObject, CurrentLearningState, WorkingSetItem


class WorkingSetService:
    async def get_or_create(self, *, session_id: str, book_id: str, chapter_id: str | None) -> CurrentLearningState:
        return CurrentLearningState(book_id=book_id, chapter_id=chapter_id)

    async def update_from_objects(
        self, *, session_id: str, state: CurrentLearningState, objects: list[ContextObject]
    ) -> CurrentLearningState:
        return self.project_from_objects(state=state, objects=objects)

    @staticmethod
    def project_from_objects(*, state: CurrentLearningState, objects: list[ContextObject]) -> CurrentLearningState:
        if not objects:
            return state
        items = [
            WorkingSetItem(
                source_id=obj.source_id,
                block_id=obj.block_id,
                object_id=obj.object_id,
                label=obj.label,
                object_type=obj.object_type,
                page_start=obj.page_start,
                heading_path=obj.heading_path,
                role="focus" if index == 0 else "support",
                event_state="injected",
            )
            for index, obj in enumerate(objects)
        ]
        focus = objects[0]
        return state.model_copy(
            update={
                "section_title": focus.heading_path[-1] if focus.heading_path else state.section_title,
                "focus_source_id": focus.source_id,
                "focus_object_id": focus.object_id,
                "focus_block_id": focus.block_id,
                "focus_label": focus.label,
                "working_set": list({item.source_id: item for item in [*items, *state.working_set]}.values())[:20],
                "recent_source_ids": list(dict.fromkeys([o.source_id for o in objects] + state.recent_source_ids))[:20],
                "support_object_ids": list(
                    dict.fromkeys([o.object_id for o in objects[1:] if o.object_id] + state.support_object_ids)
                )[:20],
                "last_resolved_reference": focus.label or state.last_resolved_reference,
            }
        )
