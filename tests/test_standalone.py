from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from structured_math_retrieval.artifacts import readonly_db, require_new_output
from structured_math_retrieval.config import Settings, load_settings
from structured_math_retrieval.db.schema import Base
from structured_math_retrieval.integrity import current_corpus_signature, verify_independent_protocol
from structured_math_retrieval.migration import verified_manifest
from structured_math_retrieval.runtime import RetrievalRuntime


def test_configuration_cli_env_dotenv_yaml_precedence(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config"
    config.mkdir()
    (config / "default.yaml").write_text("embedding_dimensions: 64\nnetwork_mode: offline\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "SMR_EMBEDDING_DIMENSIONS=256\nSILICONFLOW_API_KEY=private-test-value\n", encoding="utf-8"
    )
    monkeypatch.setenv("SMR_EMBEDDING_DIMENSIONS", "512")
    value = load_settings(config / "default.yaml")
    assert value.embedding_dimensions == 512
    assert value.data_dir == tmp_path / "data"
    assert value.has_siliconflow_api_key
    assert "private-test-value" not in json.dumps(value.public_dict())
    assert "private-test-value" not in repr(value)
    assert load_settings(config / "default.yaml", overrides={"embedding_dimensions": 1024}).embedding_dimensions == 1024


def test_configuration_rejects_unknown_keys_and_yaml_secrets(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text("typo_key: true", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_settings(path)
    path.write_text("siliconflow_api_key: forbidden-secret", encoding="utf-8")
    with pytest.raises(ValueError, match="API keys belong"):
        load_settings(path)
    path.write_text('!!python/object/apply:os.system ["echo forbidden"]', encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_settings(path)


def test_output_overwrite_and_sealed_parent_guards(tmp_path: Path) -> None:
    require_new_output(tmp_path / "fresh")
    with pytest.raises(FileExistsError):
        require_new_output(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "SEAL.sha256").write_text("seal")
    with pytest.raises(ValueError, match="sealed"):
        require_new_output(tmp_path / "nested" / "fresh")


def test_readonly_database_closes_handle_for_windows_atomic_replace(tmp_path: Path) -> None:
    path = tmp_path / "test.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE example(id INTEGER)")
    connection.close()
    with readonly_db(path) as connection:
        assert connection.execute("SELECT count(*) FROM example").fetchone()[0] == 0
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("INSERT INTO example VALUES (1)")
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    path.replace(tmp_path / "renamed.sqlite3")


def test_retrieval_schema_excludes_teaching_and_personal_session_tables() -> None:
    tables = set(Base.metadata.tables)
    assert len(tables) == 19
    assert not tables & {
        "study_sessions",
        "conversation_messages",
        "codex_threads",
        "tutor_evaluation_runs",
        "user_feedback",
    }
    assert {"document_embeddings", "retrieval_evaluation_cases", "textbook_objects"} <= tables


@pytest.mark.asyncio
async def test_independent_dataset_fails_before_query_or_network(settings: Settings) -> None:
    async with RetrievalRuntime(settings) as runtime:
        dataset = await runtime.evaluations.get_or_create_dataset(
            name="synthetic-unreviewed", split="sealed", book_ids=[], prompt_hash="synthetic"
        )
        with pytest.raises(ValueError, match="human approval and freezing"):
            await runtime.evaluate(dataset.id)
        assert runtime.offline_embedding.calls == 0


@pytest.mark.asyncio
async def test_multiple_parsed_only_imports_are_content_addressed_and_deduplicate(
    settings: Settings, tmp_path: Path
) -> None:
    async with RetrievalRuntime(settings) as runtime:
        a = tmp_path / "a"
        b = tmp_path / "b"
        a.mkdir()
        b.mkdir()
        (a / "book.md").write_text(
            "# Chapter 1 Sequences\n\n## 1.1 Bounds\n\nTheorem 1.1 Every increasing bounded real sequence converges.\n\nProof. Use the supremum.\n",
            encoding="utf-8",
        )
        (b / "book.md").write_text(
            "# Chapter 1 Sets\n\n## 1.1 Operations\n\nDefinition 1.1 The empty set has no members.\n", encoding="utf-8"
        )
        first = await runtime.books.import_parsed_directory(title="Synthetic A", parsed_dir=a)
        second = await runtime.books.import_parsed_directory(title="Synthetic B", parsed_dir=b)
        again = await runtime.books.import_parsed_directory(title="Synthetic A", parsed_dir=a)
        assert first.status == second.status == "ready"
        assert first.sha256 and first.sha256 != second.sha256
        assert first.book_id != second.book_id
        assert again.duplicate and again.book_id == first.book_id
        result = await runtime.search(book_id=first.book_id, query="Locate Theorem 1.1", profile="v3")
        assert result.primary_objects
        lexical = await runtime.search(book_id=first.book_id, query="Theorem 1.1", profile="lexical")
        assert lexical.retrieval_profile.value == "lexical"
        assert lexical.primary_objects
        assert any(obj.label == "Theorem 1.1" for obj in lexical.primary_objects)
        missing = await runtime.search(book_id=first.book_id, query="Theorem 9.9", profile="lexical")
        assert not missing.primary_objects
        assert not lexical.request.keyword_ai_used
        assert all(candidate.source_type.value != "semantic" for candidate in lexical.available_candidates)
        assert runtime.offline_embedding.calls == 0


def test_migration_rejects_tampered_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "SEAL.sha256").write_text("0" * 64 + "  manifest.json")
    with pytest.raises(ValueError, match="trusted receipt"):
        verified_manifest(tmp_path)


def test_module_entrypoint_help_has_no_legacy_runtime_import() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "structured_math_retrieval", "--help"], capture_output=True, text=True, encoding="utf-8"
    )
    assert result.returncode == 0
    assert "replay" in result.stdout and "import-evidence" in result.stdout
    code = 'import sys; import structured_math_retrieval.runtime; assert not any(n=="math_tutor" or n.startswith("math_tutor.") for n in sys.modules); print("ok")'
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_native_corpus_fingerprint_and_preregistration_guard(settings: Settings) -> None:
    async with RetrievalRuntime(settings):
        first = current_corpus_signature(settings)
        assert first == current_corpus_signature(settings)
        with pytest.raises(ValueError, match="preregistered protocol"):
            verify_independent_protocol(settings, "syntheticdataset", "v3")


@pytest.mark.asyncio
async def test_runtime_refuses_to_turn_a_legacy_app_database_into_a_retrieval_store(settings: Settings) -> None:
    from contextlib import closing

    from structured_math_retrieval.artifacts import sha256

    with closing(sqlite3.connect(settings.app_db_path)) as connection:
        connection.execute("CREATE TABLE study_sessions(id TEXT)")
        connection.commit()
    before = sha256(settings.app_db_path)
    with pytest.raises(ValueError, match="refusing to alter"):
        async with RetrievalRuntime(settings):
            raise AssertionError("must not enter")
    assert sha256(settings.app_db_path) == before
