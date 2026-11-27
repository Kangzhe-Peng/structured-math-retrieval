"""Persistence for evidence-calibrated textbook retrieval v2.0."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import (
    RetrievalCandidateTrace,
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
    RetrievalEvaluationRun,
    TermQualityReport,
    TextbookIndexManifest,
    TextbookObject,
    TextbookObjectEvent,
    TextbookObjectRelation,
)


class TextbookObjectRepository(Repository):
    async def list_for_book(self, book_id: str, *, status: str | None = "active") -> list[TextbookObject]:
        query = select(TextbookObject).where(TextbookObject.book_id == book_id)
        if status is not None:
            query = query.where(TextbookObject.status == status)
        query = query.order_by(TextbookObject.page_start, TextbookObject.canonical_label, TextbookObject.id)
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def get(self, object_id: str) -> TextbookObject | None:
        async with self._session() as session:
            return await session.get(TextbookObject, object_id)

    async def get_many(self, object_ids: list[str]) -> list[TextbookObject]:
        if not object_ids:
            return []
        query = select(TextbookObject).where(TextbookObject.id.in_(object_ids))
        async with self._session() as session:
            rows = list((await session.execute(query)).scalars().all())
        by_id = {row.id: row for row in rows}
        return [by_id[value] for value in object_ids if value in by_id]

    async def sync(self, book_id: str, specs: list[dict[str, Any]]) -> list[TextbookObject]:
        async with self._session() as session:
            rows = list(
                (await session.execute(select(TextbookObject).where(TextbookObject.book_id == book_id))).scalars().all()
            )
            by_alignment: dict[str, list[TextbookObject]] = {}
            for row in rows:
                by_alignment.setdefault(row.alignment_key, []).append(row)
            seen: set[str] = set()
            active: list[TextbookObject] = []
            for spec in specs:
                matches = by_alignment.get(str(spec["alignment_key"]), [])
                exact_matches = [row for row in matches if row.content_hash == spec["content_hash"]]
                exact = next((row for row in exact_matches if row.status == "active"), None)
                exact = exact or next(iter(exact_matches), None)
                if exact is not None:
                    for key, value in spec.items():
                        setattr(exact, key, value)
                    exact.status = "active"
                    exact.superseded_by = None
                    for old in matches:
                        if old.id != exact.id and old.status == "active":
                            old.status = "superseded"
                            old.superseded_by = exact.id
                    seen.add(exact.id)
                    active.append(exact)
                    continue
                created = TextbookObject(book_id=book_id, **spec)
                session.add(created)
                await session.flush()
                active.append(created)
                seen.add(created.id)
                for old in matches:
                    old.status = "superseded"
                    old.superseded_by = created.id
            for row in rows:
                if row.id not in seen and row.status == "active":
                    row.status = "stale"
            await session.commit()
            for row in active:
                await session.refresh(row)
            return active

    async def object_ids_by_block(self, book_id: str) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for row in await self.list_for_book(book_id):
            for block_id in row.source_block_ids:
                result.setdefault(block_id, []).append(row.id)
        return result


class TermQualityReportRepository(Repository):
    async def create(self, **values: Any) -> TermQualityReport:
        row = TermQualityReport(**values)
        async with self._session() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def latest(self, book_id: str) -> TermQualityReport | None:
        query = (
            select(TermQualityReport)
            .where(TermQualityReport.book_id == book_id)
            .order_by(TermQualityReport.created_at.desc())
            .limit(1)
        )
        async with self._session() as session:
            return (await session.execute(query)).scalar_one_or_none()


class TextbookRelationRepository(Repository):
    async def replace_for_book(self, book_id: str, relations: list[dict[str, Any]]) -> int:
        async with self._session() as session:
            await session.execute(delete(TextbookObjectRelation).where(TextbookObjectRelation.book_id == book_id))
            session.add_all(TextbookObjectRelation(book_id=book_id, **relation) for relation in relations)
            await session.commit()
        return len(relations)

    async def dependencies(self, object_ids: list[str], *, limit: int = 20) -> list[TextbookObjectRelation]:
        if not object_ids:
            return []
        query = (
            select(TextbookObjectRelation)
            .where(
                TextbookObjectRelation.source_object_id.in_(object_ids),
                TextbookObjectRelation.review_status == "approved",
                TextbookObjectRelation.confidence >= 0.8,
            )
            .order_by(TextbookObjectRelation.confidence.desc(), TextbookObjectRelation.id)
            .limit(limit)
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())


class IndexManifestRepository(Repository):
    async def get(self, book_id: str, asset_type: str, version: str) -> TextbookIndexManifest | None:
        query = select(TextbookIndexManifest).where(
            TextbookIndexManifest.book_id == book_id,
            TextbookIndexManifest.asset_type == asset_type,
            TextbookIndexManifest.version == version,
        )
        async with self._session() as session:
            return (await session.execute(query.limit(1))).scalar_one_or_none()

    async def upsert(self, *, book_id: str, asset_type: str, version: str, **values: Any) -> TextbookIndexManifest:
        query = select(TextbookIndexManifest).where(
            TextbookIndexManifest.book_id == book_id,
            TextbookIndexManifest.asset_type == asset_type,
            TextbookIndexManifest.version == version,
        )
        async with self._session() as session:
            row = (await session.execute(query.limit(1))).scalar_one_or_none()
            if row is None:
                row = TextbookIndexManifest(book_id=book_id, asset_type=asset_type, version=version)
                session.add(row)
            for key, value in values.items():
                setattr(row, key, value)
            await session.commit()
            await session.refresh(row)
            return row

    async def active(self, book_id: str, asset_type: str) -> TextbookIndexManifest | None:
        query = (
            select(TextbookIndexManifest)
            .where(
                TextbookIndexManifest.book_id == book_id,
                TextbookIndexManifest.asset_type == asset_type,
                TextbookIndexManifest.status == "ready",
            )
            .order_by(TextbookIndexManifest.activated_at.desc(), TextbookIndexManifest.updated_at.desc())
            .limit(1)
        )
        async with self._session() as session:
            return (await session.execute(query)).scalar_one_or_none()

    async def list_for_book(self, book_id: str) -> list[TextbookIndexManifest]:
        query = (
            select(TextbookIndexManifest)
            .where(TextbookIndexManifest.book_id == book_id)
            .order_by(TextbookIndexManifest.asset_type, TextbookIndexManifest.updated_at.desc())
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def mark_other_versions_stale(self, book_id: str, asset_type: str, active_version: str) -> None:
        query = select(TextbookIndexManifest).where(
            TextbookIndexManifest.book_id == book_id,
            TextbookIndexManifest.asset_type == asset_type,
            TextbookIndexManifest.version != active_version,
            TextbookIndexManifest.status == "ready",
        )
        async with self._session() as session:
            for row in (await session.execute(query)).scalars().all():
                row.status = "stale"
            await session.commit()


class RetrievalEvaluationRepository(Repository):
    async def get_dataset(self, dataset_id: str) -> RetrievalEvaluationDataset | None:
        async with self._session() as session:
            return await session.get(RetrievalEvaluationDataset, dataset_id)

    async def get_dataset_by_name(self, name: str) -> RetrievalEvaluationDataset | None:
        async with self._session() as session:
            return (
                await session.execute(select(RetrievalEvaluationDataset).where(RetrievalEvaluationDataset.name == name))
            ).scalar_one_or_none()

    async def get_or_create_dataset(
        self, *, name: str, split: str, book_ids: list[str], prompt_hash: str | None = None
    ) -> RetrievalEvaluationDataset:
        async with self._session() as session:
            row = (
                await session.execute(select(RetrievalEvaluationDataset).where(RetrievalEvaluationDataset.name == name))
            ).scalar_one_or_none()
            if row is None:
                row = RetrievalEvaluationDataset(
                    name=name,
                    split=split,
                    book_ids=book_ids,
                    prompt_hash=prompt_hash,
                )
                session.add(row)
                await session.commit()
                await session.refresh(row)
            else:
                row.split = split
                row.book_ids = book_ids
                row.prompt_hash = prompt_hash
                row.status = "draft"
                await session.commit()
                await session.refresh(row)
            return row

    async def freeze_dataset(self, dataset_id: str) -> RetrievalEvaluationDataset:
        """Freeze a fully reviewed sealed dataset before any result is generated."""

        async with self._session() as session:
            row = await session.get(RetrievalEvaluationDataset, dataset_id)
            if row is None:
                raise ValueError(f"evaluation dataset not found: {dataset_id}")
            if row.status != "draft" or row.split != "sealed":
                raise ValueError("only a draft sealed dataset may be frozen")
            cases = list(
                (
                    await session.execute(
                        select(RetrievalEvaluationCase).where(RetrievalEvaluationCase.dataset_id == dataset_id)
                    )
                )
                .scalars()
                .all()
            )
            if not cases or any(value.review_status != "approved" for value in cases):
                raise ValueError("all sealed cases must be approved before freezing")
            run_count = await session.scalar(
                select(func.count(RetrievalEvaluationRun.id)).where(RetrievalEvaluationRun.dataset_id == dataset_id)
            )
            if run_count:
                raise ValueError("sealed dataset already has result snapshots and cannot be newly frozen")
            if not row.prompt_hash:
                raise ValueError("sealed dataset must carry an authoring prompt hash")
            row.status = "frozen"
            await session.commit()
            await session.refresh(row)
            return row

    async def invalidate_datasets(self, names: list[str]) -> int:
        if not names:
            return 0
        async with self._session() as session:
            rows = list(
                (
                    await session.execute(
                        select(RetrievalEvaluationDataset).where(RetrievalEvaluationDataset.name.in_(names))
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                row.status = "invalidated"
            await session.commit()
            return len(rows)

    async def replace_all_cases(self, dataset_id: str, cases: list[dict[str, Any]]) -> list[RetrievalEvaluationCase]:
        async with self._session() as session:
            dataset = await session.get(RetrievalEvaluationDataset, dataset_id)
            if dataset is None:
                raise ValueError(f"evaluation dataset not found: {dataset_id}")
            if dataset.status != "draft":
                raise ValueError("only draft datasets may replace all cases")
            await session.execute(
                delete(RetrievalEvaluationCase).where(RetrievalEvaluationCase.dataset_id == dataset_id)
            )
            rows = [RetrievalEvaluationCase(dataset_id=dataset_id, **case) for case in cases]
            session.add_all(rows)
            await session.commit()
            for row in rows:
                await session.refresh(row)
            return rows

    async def replace_draft_cases(self, dataset_id: str, cases: list[dict[str, Any]]) -> list[RetrievalEvaluationCase]:
        async with self._session() as session:
            await session.execute(
                delete(RetrievalEvaluationCase).where(
                    RetrievalEvaluationCase.dataset_id == dataset_id,
                    RetrievalEvaluationCase.review_status == "pending",
                )
            )
            rows = [RetrievalEvaluationCase(dataset_id=dataset_id, **case) for case in cases]
            session.add_all(rows)
            await session.commit()
            for row in rows:
                await session.refresh(row)
            return rows

    async def list_datasets(self) -> list[RetrievalEvaluationDataset]:
        async with self._session() as session:
            return list(
                (
                    await session.execute(
                        select(RetrievalEvaluationDataset).order_by(RetrievalEvaluationDataset.created_at)
                    )
                )
                .scalars()
                .all()
            )

    async def list_cases(self, dataset_id: str) -> list[RetrievalEvaluationCase]:
        query = (
            select(RetrievalEvaluationCase)
            .where(RetrievalEvaluationCase.dataset_id == dataset_id)
            .order_by(
                RetrievalEvaluationCase.ordinal,
                RetrievalEvaluationCase.created_at,
                RetrievalEvaluationCase.id,
            )
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def append_case(self, dataset_id: str, values: dict[str, Any]) -> RetrievalEvaluationCase:
        async with self._session() as session:
            dataset = await session.get(RetrievalEvaluationDataset, dataset_id)
            if dataset is None:
                raise ValueError(f"evaluation dataset not found: {dataset_id}")
            if dataset.status != "draft":
                raise ValueError("only draft datasets accept collected cases")
            if values.get("book_id") not in dataset.book_ids:
                raise ValueError("collected case book is outside the dataset scope")
            maximum = await session.scalar(
                select(func.max(RetrievalEvaluationCase.ordinal)).where(
                    RetrievalEvaluationCase.dataset_id == dataset_id
                )
            )
            row = RetrievalEvaluationCase(
                dataset_id=dataset_id,
                ordinal=int(maximum or 0) + 1,
                review_status="pending",
                revision=1,
                **values,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def set_case_review(self, case_id: str, status: str) -> RetrievalEvaluationCase | None:
        async with self._session() as session:
            row = await session.get(RetrievalEvaluationCase, case_id)
            if row is None:
                return None
            dataset = await session.get(RetrievalEvaluationDataset, row.dataset_id)
            if dataset is None or dataset.status != "draft":
                raise ValueError("only draft evaluation cases may be reviewed")
            row.review_status = status
            row.revision += 1
            await session.commit()
            await session.refresh(row)
            return row

    async def update_case(self, case_id: str, values: dict[str, Any]) -> RetrievalEvaluationCase | None:
        allowed = {
            "user_message",
            "focus_ref",
            "source_requirement",
            "expected_section_ids",
            "expected_primary_object_ids",
            "acceptable_object_ids",
            "forbidden_object_ids",
            "max_primary",
            "expected_mode",
            "expected_status",
            "relation_type",
            "relation_direction",
            "expected_dependency_ids",
            "evidence_block_ids",
            "query_style",
            "target_keywords",
            "distractor_keywords",
            "banned_anchor_terms",
            "authoring_notes",
            "review_notes",
            "review_status",
        }
        unexpected = set(values) - allowed
        if unexpected:
            raise ValueError(f"unsupported evaluation fields: {sorted(unexpected)}")
        async with self._session() as session:
            row = await session.get(RetrievalEvaluationCase, case_id)
            if row is None:
                return None
            dataset = await session.get(RetrievalEvaluationDataset, row.dataset_id)
            if dataset is None or dataset.status != "draft":
                raise ValueError("only draft evaluation cases may be edited")
            for key, value in values.items():
                setattr(row, key, value)
            row.revision += 1
            await session.commit()
            await session.refresh(row)
            return row

    async def create_run(self, **values: Any) -> RetrievalEvaluationRun:
        row = RetrievalEvaluationRun(**values)
        async with self._session() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def annotate_run(
        self,
        run_id: str,
        *,
        dataset_id: str,
        case_id: str,
        metrics: dict[str, float],
        result_payload: dict[str, Any] | None = None,
    ) -> RetrievalEvaluationRun | None:
        async with self._session() as session:
            row = await session.get(RetrievalEvaluationRun, run_id)
            if row is None:
                return None
            row.dataset_id = dataset_id
            row.case_id = case_id
            row.metrics_json = metrics
            if result_payload is not None:
                row.result_payload = result_payload
            await session.commit()
            await session.refresh(row)
            return row

    async def set_run_review(
        self, run_id: str, *, status: str, notes: str | None = None
    ) -> RetrievalEvaluationRun | None:
        if status not in {"pending", "approved", "rejected"}:
            raise ValueError(f"unsupported evaluation-run review status: {status}")
        async with self._session() as session:
            row = await session.get(RetrievalEvaluationRun, run_id)
            if row is None:
                return None
            row.review_status = status
            row.review_notes = notes.strip() if notes and notes.strip() else None
            row.reviewed_at = datetime.now(UTC) if status != "pending" else None
            await session.commit()
            await session.refresh(row)
            return row

    async def add_traces(self, run_id: str, traces: list[dict[str, Any]]) -> None:
        async with self._session() as session:
            session.add_all(RetrievalCandidateTrace(run_id=run_id, **trace) for trace in traces)
            await session.commit()

    async def list_runs(self, *, dataset_id: str | None = None, limit: int = 200) -> list[RetrievalEvaluationRun]:
        query = select(RetrievalEvaluationRun)
        if dataset_id is not None:
            query = query.where(RetrievalEvaluationRun.dataset_id == dataset_id)
        query = query.order_by(RetrievalEvaluationRun.created_at.desc()).limit(limit)
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def list_traces_for_runs(self, run_ids: list[str]) -> list[RetrievalCandidateTrace]:
        if not run_ids:
            return []
        query = (
            select(RetrievalCandidateTrace)
            .where(RetrievalCandidateTrace.run_id.in_(run_ids))
            .order_by(RetrievalCandidateTrace.run_id, RetrievalCandidateTrace.rank)
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def mark_tutor_used(self, run_id: str, object_ids: list[str]) -> None:
        if not object_ids:
            return
        query = select(RetrievalCandidateTrace).where(
            RetrievalCandidateTrace.run_id == run_id,
            RetrievalCandidateTrace.object_id.in_(object_ids),
        )
        async with self._session() as session:
            for row in (await session.execute(query)).scalars().all():
                row.tutor_used = True
            await session.commit()


class TextbookObjectEventRepository(Repository):
    async def append(
        self,
        *,
        session_id: str,
        book_id: str,
        object_id: str | None,
        retrieval_run_id: str | None,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> TextbookObjectEvent:
        row = TextbookObjectEvent(
            session_id=session_id,
            book_id=book_id,
            object_id=object_id,
            retrieval_run_id=retrieval_run_id,
            event_type=event_type,
            payload=payload or {},
        )
        async with self._session() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def list_for_session(self, session_id: str, *, limit: int = 200) -> list[TextbookObjectEvent]:
        query = (
            select(TextbookObjectEvent)
            .where(TextbookObjectEvent.session_id == session_id)
            .order_by(TextbookObjectEvent.created_at.desc())
            .limit(limit)
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def list_by_event_type(self, event_type: str, *, limit: int = 500) -> list[TextbookObjectEvent]:
        query = (
            select(TextbookObjectEvent)
            .where(TextbookObjectEvent.event_type == event_type)
            .order_by(TextbookObjectEvent.created_at.desc())
            .limit(limit)
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def append_many(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        async with self._session() as session:
            session.add_all(TextbookObjectEvent(**row) for row in rows)
            await session.commit()


def activated_now() -> datetime:
    return datetime.now(UTC)
