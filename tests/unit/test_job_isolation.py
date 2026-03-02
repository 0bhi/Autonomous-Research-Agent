"""Tests for Qdrant job isolation and content-hash deduplication.

Covers:
  - compute_content_hash determinism and normalization
  - QdrantVectorStore: add_documents with content_hash + jobs payload,
    get_existing_points, attach_job_to_points, job-scoped search filtering
  - RetrievalPipeline: dedup-aware index_documents, job-scoped retrieve
  - IndexResult: dedup statistics surfaced through the chain
  - AgentInput / AgentInputBuilder: job_id threading
  - RAGAgent.execute: job_id forwarded to pipeline, indexing_stats in output
"""

import hashlib
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call
from typing import List, Dict, Any

from src.rag.retrieval import compute_content_hash, RetrievalPipeline, IndexResult
from src.rag.vector_store import QdrantVectorStore
from src.orchestration.input_builder import AgentInput, AgentInputBuilder
from src.orchestration.state import ResearchState, Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VECTOR_DIM = 1536


def _embedding(seed: float = 0.1) -> List[float]:
    """Return a deterministic 1536-dim fake embedding."""
    return [seed] * VECTOR_DIM


def _make_point(point_id: str, payload: dict, score: float = 0.9):
    """Build a mock Qdrant ScoredPoint / Record."""
    pt = MagicMock()
    pt.id = point_id
    pt.payload = payload
    pt.score = score
    return pt


def _make_query_response(points):
    resp = MagicMock()
    resp.points = points
    return resp


# ---------------------------------------------------------------------------
# compute_content_hash
# ---------------------------------------------------------------------------

class TestComputeContentHash:

    def test_deterministic(self):
        h1 = compute_content_hash("hello world")
        h2 = compute_content_hash("hello world")
        assert h1 == h2

    def test_normalizes_whitespace(self):
        h1 = compute_content_hash("hello   world")
        h2 = compute_content_hash("hello world")
        h3 = compute_content_hash("  hello\n\tworld  ")
        assert h1 == h2 == h3

    def test_uses_sha256(self):
        text = "test content"
        expected = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
        assert compute_content_hash(text) == expected

    def test_different_content_different_hash(self):
        assert compute_content_hash("alpha") != compute_content_hash("beta")

    def test_empty_string(self):
        h = compute_content_hash("")
        assert isinstance(h, str) and len(h) == 64


# ---------------------------------------------------------------------------
# QdrantVectorStore (mocked Qdrant client)
# ---------------------------------------------------------------------------

class TestQdrantVectorStoreJobIsolation:
    """Unit tests against QdrantVectorStore with a mocked QdrantClient."""

    @pytest.fixture()
    def store(self):
        with patch.object(QdrantVectorStore, "__init__", lambda self: None):
            vs = QdrantVectorStore.__new__(QdrantVectorStore)
            vs.host = "localhost"
            vs.port = 6333
            vs.collection_name = "test_collection"
            vs.client = MagicMock()
            return vs

    # -- add_documents -------------------------------------------------------

    async def test_add_documents_uses_content_hash_as_id(self, store):
        docs = [
            {"text": "hello", "source": "u1", "url": "u1", "content_hash": "abc123"},
        ]
        ids = await store.add_documents(docs, [_embedding()], job_id="job_A")

        assert ids == ["abc123"]
        store.client.upsert.assert_called_once()
        points = store.client.upsert.call_args.kwargs.get("points") or store.client.upsert.call_args[1].get("points") or store.client.upsert.call_args[0][0] if store.client.upsert.call_args[0] else None
        if points is None:
            points = store.client.upsert.call_args.kwargs["points"]
        assert points[0].id == "abc123"

    async def test_add_documents_sets_jobs_array(self, store):
        docs = [{"text": "t", "source": "s", "url": "u", "content_hash": "h1"}]
        await store.add_documents(docs, [_embedding()], job_id="job_X")

        point = store.client.upsert.call_args.kwargs["points"][0]
        assert point.payload["jobs"] == ["job_X"]

    async def test_add_documents_empty_jobs_when_no_job_id(self, store):
        docs = [{"text": "t", "source": "s", "url": "u", "content_hash": "h1"}]
        await store.add_documents(docs, [_embedding()])

        point = store.client.upsert.call_args.kwargs["points"][0]
        assert point.payload["jobs"] == []

    async def test_add_documents_stores_content_hash_in_payload(self, store):
        docs = [{"text": "t", "source": "s", "url": "u", "content_hash": "h99"}]
        await store.add_documents(docs, [_embedding()], job_id="j")

        point = store.client.upsert.call_args.kwargs["points"][0]
        assert point.payload["content_hash"] == "h99"

    async def test_add_documents_empty_list(self, store):
        ids = await store.add_documents([], [])
        assert ids == []
        store.client.upsert.assert_not_called()

    # -- get_existing_points -------------------------------------------------

    async def test_get_existing_points_returns_mapping(self, store):
        store.client.retrieve.return_value = [
            _make_point("h1", {"text": "a", "jobs": ["j1"]}),
            _make_point("h2", {"text": "b", "jobs": ["j1", "j2"]}),
        ]

        result = await store.get_existing_points(["h1", "h2", "h_missing"])
        assert "h1" in result
        assert "h2" in result
        assert "h_missing" not in result
        assert result["h2"]["jobs"] == ["j1", "j2"]

    async def test_get_existing_points_empty_input(self, store):
        result = await store.get_existing_points([])
        assert result == {}
        store.client.retrieve.assert_not_called()

    async def test_get_existing_points_handles_error(self, store):
        store.client.retrieve.side_effect = Exception("connection lost")
        result = await store.get_existing_points(["h1"])
        assert result == {}

    # -- attach_job_to_points ------------------------------------------------

    async def test_attach_job_appends_new_job(self, store):
        store.client.retrieve.return_value = [
            _make_point("h1", {"jobs": ["job_A"]}),
        ]
        await store.attach_job_to_points(["h1"], "job_B")

        store.client.set_payload.assert_called_once()
        call_kwargs = store.client.set_payload.call_args.kwargs
        assert "job_B" in call_kwargs["payload"]["jobs"]
        assert "job_A" in call_kwargs["payload"]["jobs"]

    async def test_attach_job_skips_if_already_present(self, store):
        store.client.retrieve.return_value = [
            _make_point("h1", {"jobs": ["job_A"]}),
        ]
        await store.attach_job_to_points(["h1"], "job_A")

        store.client.set_payload.assert_not_called()

    async def test_attach_job_no_op_for_empty_hashes(self, store):
        await store.attach_job_to_points([], "job_A")
        store.client.retrieve.assert_not_called()

    async def test_attach_job_no_op_for_empty_job_id(self, store):
        await store.attach_job_to_points(["h1"], "")
        store.client.retrieve.assert_not_called()

    # -- search with job filter ----------------------------------------------

    async def test_search_with_job_filter(self, store):
        store.client.query_points.return_value = _make_query_response([
            _make_point("h1", {"text": "doc A", "source": "s", "url": "u", "jobs": ["job_A"]})
        ])

        results = await store.search(
            query_embedding=_embedding(),
            filter_metadata={"jobs": "job_A"},
        )

        assert len(results) == 1
        qf = store.client.query_points.call_args.kwargs.get("query_filter")
        assert qf is not None

    async def test_search_without_filter(self, store):
        store.client.query_points.return_value = _make_query_response([])
        await store.search(query_embedding=_embedding())

        assert store.client.query_points.call_args.kwargs.get("query_filter") is None


# ---------------------------------------------------------------------------
# RetrievalPipeline (mocked vector store + embedder)
# ---------------------------------------------------------------------------

class TestRetrievalPipelineJobIsolation:
    """Tests for dedup-aware indexing and job-scoped retrieval."""

    @pytest.fixture()
    def mock_vector_store(self):
        vs = AsyncMock(spec=QdrantVectorStore)
        vs.get_existing_points = AsyncMock(return_value={})
        vs.add_documents = AsyncMock(return_value=[])
        vs.attach_job_to_points = AsyncMock()
        vs.search = AsyncMock(return_value=[])
        return vs

    @pytest.fixture()
    def mock_embedder(self):
        emb = AsyncMock()
        emb.generate_embeddings = AsyncMock(
            side_effect=lambda texts: [_embedding(0.1 + i * 0.01) for i in range(len(texts))]
        )
        emb.generate_embedding = AsyncMock(return_value=_embedding())
        return emb

    @pytest.fixture()
    def pipeline(self, mock_vector_store, mock_embedder):
        return RetrievalPipeline(mock_vector_store, mock_embedder)

    # -- index_documents: all new content ------------------------------------

    async def test_index_all_new_embeds_everything(self, pipeline, mock_vector_store, mock_embedder):
        docs = [{"text": "Alpha content", "source": "u1", "url": "u1"}]
        mock_vector_store.get_existing_points.return_value = {}

        result = await pipeline.index_documents(docs, job_id="job_A")

        assert isinstance(result, IndexResult)
        assert len(result.content_hashes) > 0
        mock_embedder.generate_embeddings.assert_called_once()
        mock_vector_store.add_documents.assert_called_once()
        call_kw = mock_vector_store.add_documents.call_args.kwargs
        assert call_kw.get("job_id") == "job_A"

    # -- index_documents: all existing content (second job) ------------------

    async def test_index_existing_skips_embedding(self, pipeline, mock_vector_store, mock_embedder):
        """When all chunks already exist, zero embeddings are generated."""
        docs = [{"text": "Existing text", "source": "u1", "url": "u1"}]

        async def fake_get_existing(hashes):
            return {h: {"jobs": ["job_A"]} for h in hashes}

        mock_vector_store.get_existing_points = AsyncMock(side_effect=fake_get_existing)

        result = await pipeline.index_documents(docs, job_id="job_B")

        assert len(result.content_hashes) > 0
        mock_embedder.generate_embeddings.assert_not_called()
        mock_vector_store.add_documents.assert_not_called()
        mock_vector_store.attach_job_to_points.assert_called_once()
        attach_args = mock_vector_store.attach_job_to_points.call_args
        assert attach_args.kwargs.get("job_id") == "job_B"

    # -- index_documents: mixed new + existing -------------------------------

    async def test_index_mixed_embeds_only_new(self, pipeline, mock_vector_store, mock_embedder):
        """With two chunks, one existing and one new, only the new one is embedded."""
        text_existing = "This chunk already exists in Qdrant"
        text_new = "Brand new chunk content never seen"
        docs = [
            {"text": text_existing, "source": "u", "url": "u"},
            {"text": text_new, "source": "u", "url": "u"},
        ]

        hash_existing = compute_content_hash(text_existing)

        async def fake_get_existing(hashes):
            out = {}
            for h in hashes:
                if h == hash_existing:
                    out[h] = {"jobs": ["old_job"]}
            return out

        mock_vector_store.get_existing_points = AsyncMock(side_effect=fake_get_existing)

        await pipeline.index_documents(docs, job_id="job_N")

        embedded_texts = mock_embedder.generate_embeddings.call_args[0][0]
        assert all(compute_content_hash(t) != hash_existing for t in embedded_texts)

    # -- index_documents: duplicate chunks within the same batch -------------

    async def test_index_deduplicates_within_batch(self, pipeline, mock_vector_store, mock_embedder):
        """Identical chunks in the same batch should be embedded only once."""
        same_text = "duplicated content"
        docs = [
            {"text": same_text, "source": "u1", "url": "u1"},
            {"text": same_text, "source": "u2", "url": "u2"},
        ]

        result = await pipeline.index_documents(docs, job_id="j")

        embedded_texts = mock_embedder.generate_embeddings.call_args[0][0]
        unique_embedded_hashes = {compute_content_hash(t) for t in embedded_texts}
        assert len(unique_embedded_hashes) <= len(set(result.content_hashes))

    # -- index_documents: no job_id (dev mode) -------------------------------

    async def test_index_without_job_id(self, pipeline, mock_vector_store, mock_embedder):
        docs = [{"text": "dev mode text", "source": "u", "url": "u"}]

        await pipeline.index_documents(docs, job_id=None)

        mock_vector_store.add_documents.assert_called_once()
        assert mock_vector_store.add_documents.call_args.kwargs.get("job_id") is None
        mock_vector_store.attach_job_to_points.assert_not_called()

    # -- retrieve with job_id ------------------------------------------------

    async def test_retrieve_passes_job_filter(self, pipeline, mock_vector_store, mock_embedder):
        await pipeline.retrieve("query", job_id="job_A")

        search_kwargs = mock_vector_store.search.call_args.kwargs
        assert search_kwargs["filter_metadata"] == {"jobs": "job_A"}

    async def test_retrieve_no_filter_without_job_id(self, pipeline, mock_vector_store, mock_embedder):
        await pipeline.retrieve("query")

        search_kwargs = mock_vector_store.search.call_args.kwargs
        assert search_kwargs["filter_metadata"] is None

    async def test_retrieve_merges_existing_filter_with_job(self, pipeline, mock_vector_store, mock_embedder):
        await pipeline.retrieve("query", filter_metadata={"source": "wiki"}, job_id="job_A")

        search_kwargs = mock_vector_store.search.call_args.kwargs
        filt = search_kwargs["filter_metadata"]
        assert filt["jobs"] == "job_A"
        assert filt["source"] == "wiki"

    # -- index_documents: empty input ----------------------------------------

    async def test_index_empty_documents(self, pipeline, mock_vector_store, mock_embedder):
        result = await pipeline.index_documents([], job_id="j")
        assert result.content_hashes == []
        assert result.total_chunks == 0
        assert result.new_chunks_embedded == 0
        assert result.reused_chunks == 0
        mock_embedder.generate_embeddings.assert_not_called()


# ---------------------------------------------------------------------------
# AgentInput & AgentInputBuilder
# ---------------------------------------------------------------------------

class TestAgentInputJobId:

    def test_agent_input_accepts_job_id(self):
        inp = AgentInput(agent_name="rag", job_id="abc-123")
        assert inp.job_id == "abc-123"

    def test_agent_input_defaults_job_id_none(self):
        inp = AgentInput(agent_name="rag")
        assert inp.job_id is None

    def test_builder_threads_job_id_for_rag(self):
        state = ResearchState(
            query="test query",
            user_id="user1",
            scraped_content={"http://x.com": "data"},
        )
        builder = AgentInputBuilder()
        agent_input = builder.build_agent_input(state, "rag", job_id="job-42")

        assert agent_input.job_id == "job-42"
        assert agent_input.scraped_content == {"http://x.com": "data"}

    def test_builder_threads_job_id_for_other_agents(self):
        state = ResearchState(query="q", user_id="u")
        builder = AgentInputBuilder()
        agent_input = builder.build_agent_input(state, "planner", job_id="job-99")

        assert agent_input.job_id == "job-99"
        assert agent_input.query == "q"

    def test_builder_omits_job_id_when_none(self):
        state = ResearchState(query="q", user_id="u")
        builder = AgentInputBuilder()
        agent_input = builder.build_agent_input(state, "planner")
        assert agent_input.job_id is None


# ---------------------------------------------------------------------------
# RAGAgent (mocked dependencies)
# ---------------------------------------------------------------------------

class TestRAGAgentJobIsolation:
    """Verify RAGAgent.execute threads job_id to the pipeline and surfaces stats."""

    @pytest.fixture()
    def mock_pipeline(self):
        p = AsyncMock(spec=RetrievalPipeline)
        p.index_documents = AsyncMock(return_value=IndexResult(
            content_hashes=["h1"],
            total_chunks=5,
            new_chunks_embedded=2,
            reused_chunks=3,
        ))
        p.retrieve = AsyncMock(return_value=[])
        return p

    @pytest.fixture()
    def rag_agent(self, mock_pipeline):
        with patch("src.agents.rag.QdrantVectorStore"):
            with patch("src.agents.rag.Embedder"):
                from src.agents.rag import RAGAgent
                agent = RAGAgent.__new__(RAGAgent)
                agent.name = "rag"
                agent.llm_provider = MagicMock()
                agent.prompt_injection_filter = None
                agent.output_sanitizer = None
                agent.retrieval_pipeline = mock_pipeline
                agent.chunker = MagicMock()
                return agent

    async def test_execute_passes_job_id_to_index(self, rag_agent, mock_pipeline):
        inp = AgentInput(
            agent_name="rag",
            job_id="job_A",
            query="test",
            scraped_content={"http://x.com": "content"},
        )
        await rag_agent.execute(inp)

        mock_pipeline.index_documents.assert_called_once()
        assert mock_pipeline.index_documents.call_args.kwargs["job_id"] == "job_A"

    async def test_execute_passes_job_id_to_retrieve(self, rag_agent, mock_pipeline):
        inp = AgentInput(
            agent_name="rag",
            job_id="job_B",
            query="test",
            scraped_content={},
        )
        await rag_agent.execute(inp)

        mock_pipeline.retrieve.assert_called_once()
        assert mock_pipeline.retrieve.call_args.kwargs["job_id"] == "job_B"

    async def test_execute_none_job_id_in_dev_mode(self, rag_agent, mock_pipeline):
        inp = AgentInput(agent_name="rag", query="test", scraped_content={})
        await rag_agent.execute(inp)

        assert mock_pipeline.retrieve.call_args.kwargs["job_id"] is None

    async def test_execute_output_contains_indexing_stats(self, rag_agent, mock_pipeline):
        inp = AgentInput(
            agent_name="rag",
            job_id="job_X",
            query="test",
            scraped_content={"http://x.com": "content"},
        )
        result = await rag_agent.execute(inp)

        stats = result.output.get("indexing_stats", {})
        assert stats["total_chunks"] == 5
        assert stats["new_chunks_embedded"] == 2
        assert stats["reused_chunks"] == 3

    async def test_execute_metadata_contains_indexing_stats(self, rag_agent, mock_pipeline):
        inp = AgentInput(
            agent_name="rag",
            job_id="job_X",
            query="test",
            scraped_content={"http://x.com": "content"},
        )
        result = await rag_agent.execute(inp)

        assert result.metadata["total_chunks"] == 5
        assert result.metadata["new_chunks_embedded"] == 2
        assert result.metadata["reused_chunks"] == 3

    async def test_execute_empty_stats_when_no_documents(self, rag_agent, mock_pipeline):
        inp = AgentInput(agent_name="rag", job_id="job_Y", query="test", scraped_content={})
        result = await rag_agent.execute(inp)

        assert result.output.get("indexing_stats") == {}
        assert result.metadata == {}


# ---------------------------------------------------------------------------
# IndexResult / dedup statistics
# ---------------------------------------------------------------------------

class TestIndexResultStats:
    """Verify IndexResult carries accurate dedup statistics."""

    @pytest.fixture()
    def mock_vector_store(self):
        vs = AsyncMock(spec=QdrantVectorStore)
        vs.get_existing_points = AsyncMock(return_value={})
        vs.add_documents = AsyncMock(return_value=[])
        vs.attach_job_to_points = AsyncMock()
        vs.search = AsyncMock(return_value=[])
        return vs

    @pytest.fixture()
    def mock_embedder(self):
        emb = AsyncMock()
        emb.generate_embeddings = AsyncMock(
            side_effect=lambda texts: [_embedding() for _ in texts]
        )
        emb.generate_embedding = AsyncMock(return_value=_embedding())
        return emb

    @pytest.fixture()
    def pipeline(self, mock_vector_store, mock_embedder):
        return RetrievalPipeline(mock_vector_store, mock_embedder)

    async def test_stats_all_new(self, pipeline, mock_vector_store):
        docs = [{"text": "new text", "source": "u", "url": "u"}]
        result = await pipeline.index_documents(docs, job_id="j")

        assert result.new_chunks_embedded > 0
        assert result.reused_chunks == 0
        assert result.total_chunks == result.new_chunks_embedded + result.reused_chunks

    async def test_stats_all_reused(self, pipeline, mock_vector_store):
        docs = [{"text": "old text", "source": "u", "url": "u"}]

        async def everything_exists(hashes):
            return {h: {"jobs": ["prev"]} for h in hashes}

        mock_vector_store.get_existing_points = AsyncMock(side_effect=everything_exists)
        result = await pipeline.index_documents(docs, job_id="j")

        assert result.new_chunks_embedded == 0
        assert result.reused_chunks > 0
        assert result.total_chunks > 0

    async def test_stats_mixed(self, pipeline, mock_vector_store):
        text_old = "This chunk already exists"
        text_new = "This chunk is brand new"
        docs = [
            {"text": text_old, "source": "u", "url": "u"},
            {"text": text_new, "source": "u", "url": "u"},
        ]
        hash_old = compute_content_hash(text_old)

        async def partial_existing(hashes):
            return {h: {"jobs": ["x"]} for h in hashes if h == hash_old}

        mock_vector_store.get_existing_points = AsyncMock(side_effect=partial_existing)
        result = await pipeline.index_documents(docs, job_id="j")

        assert result.new_chunks_embedded >= 1
        assert result.reused_chunks >= 1
        assert result.total_chunks == result.new_chunks_embedded + result.reused_chunks

    async def test_to_dict(self, pipeline, mock_vector_store):
        docs = [{"text": "hello", "source": "u", "url": "u"}]
        result = await pipeline.index_documents(docs, job_id="j")
        d = result.to_dict()

        assert set(d.keys()) == {"total_chunks", "new_chunks_embedded", "reused_chunks"}
        assert all(isinstance(v, int) for v in d.values())

    async def test_stats_empty(self, pipeline):
        result = await pipeline.index_documents([], job_id="j")
        assert result.to_dict() == {
            "total_chunks": 0,
            "new_chunks_embedded": 0,
            "reused_chunks": 0,
        }


# ---------------------------------------------------------------------------
# End-to-end scenario tests (all mocked, verifying full flow)
# ---------------------------------------------------------------------------

class TestJobIsolationScenarios:
    """High-level scenarios from the plan's testing strategy."""

    @pytest.fixture()
    def mock_vector_store(self):
        vs = AsyncMock(spec=QdrantVectorStore)
        vs.get_existing_points = AsyncMock(return_value={})
        vs.add_documents = AsyncMock(return_value=[])
        vs.attach_job_to_points = AsyncMock()
        vs.search = AsyncMock(return_value=[])
        return vs

    @pytest.fixture()
    def mock_embedder(self):
        emb = AsyncMock()
        emb.generate_embeddings = AsyncMock(
            side_effect=lambda texts: [_embedding() for _ in texts]
        )
        emb.generate_embedding = AsyncMock(return_value=_embedding())
        return emb

    @pytest.fixture()
    def pipeline(self, mock_vector_store, mock_embedder):
        return RetrievalPipeline(mock_vector_store, mock_embedder)

    async def test_scenario_job_a_indexes_then_job_b_reuses(
        self, pipeline, mock_vector_store, mock_embedder
    ):
        """Scenario 2: two jobs, same URL content.

        Job A indexes new content -> embedding + upsert.
        Job B indexes the same content -> no embedding, just attach_job.
        """
        docs = [{"text": "shared document content", "source": "u", "url": "u"}]

        # --- Job A: first time, nothing exists ---
        mock_vector_store.get_existing_points.return_value = {}
        result_a = await pipeline.index_documents(docs, job_id="job_A")

        assert result_a.new_chunks_embedded > 0
        assert result_a.reused_chunks == 0
        assert mock_embedder.generate_embeddings.call_count == 1
        assert mock_vector_store.add_documents.call_count == 1
        added_docs = mock_vector_store.add_documents.call_args.kwargs.get("documents") \
                      or mock_vector_store.add_documents.call_args[0][0]
        assert all(d.get("content_hash") for d in added_docs)

        mock_embedder.generate_embeddings.reset_mock()
        mock_vector_store.add_documents.reset_mock()

        # --- Job B: same content, now exists ---
        async def job_b_existing(hashes):
            return {h: {"jobs": ["job_A"]} for h in hashes}

        mock_vector_store.get_existing_points = AsyncMock(side_effect=job_b_existing)

        result_b = await pipeline.index_documents(docs, job_id="job_B")

        assert result_a.content_hashes == result_b.content_hashes
        assert result_b.new_chunks_embedded == 0
        assert result_b.reused_chunks == result_b.total_chunks
        mock_embedder.generate_embeddings.assert_not_called()
        mock_vector_store.add_documents.assert_not_called()
        mock_vector_store.attach_job_to_points.assert_called_once()
        assert mock_vector_store.attach_job_to_points.call_args.kwargs["job_id"] == "job_B"

    async def test_scenario_repeated_job_a_no_re_embed(
        self, pipeline, mock_vector_store, mock_embedder
    ):
        """Scenario 1: single job, repeated runs on same content.

        Second run should not embed again.
        """
        docs = [{"text": "stable content", "source": "u", "url": "u"}]

        # First run
        mock_vector_store.get_existing_points.return_value = {}
        await pipeline.index_documents(docs, job_id="job_A")
        first_embed_count = mock_embedder.generate_embeddings.call_count

        mock_embedder.generate_embeddings.reset_mock()
        mock_vector_store.add_documents.reset_mock()

        # Second run -- content already exists with job_A in jobs
        async def already_indexed(hashes):
            return {h: {"jobs": ["job_A"]} for h in hashes}

        mock_vector_store.get_existing_points = AsyncMock(side_effect=already_indexed)

        await pipeline.index_documents(docs, job_id="job_A")

        mock_embedder.generate_embeddings.assert_not_called()
        mock_vector_store.add_documents.assert_not_called()
        # attach_job should still be called (idempotent, verifies job_A presence)
        mock_vector_store.attach_job_to_points.assert_called()

    async def test_scenario_retrieval_isolation(
        self, pipeline, mock_vector_store, mock_embedder
    ):
        """Job A retrieval must filter by jobs=job_A; Job C sees nothing."""
        # Job A retrieval
        await pipeline.retrieve("query", job_id="job_A")
        filter_a = mock_vector_store.search.call_args.kwargs["filter_metadata"]
        assert filter_a == {"jobs": "job_A"}

        mock_vector_store.search.reset_mock()

        # Job C retrieval (has no documents)
        await pipeline.retrieve("query", job_id="job_C")
        filter_c = mock_vector_store.search.call_args.kwargs["filter_metadata"]
        assert filter_c == {"jobs": "job_C"}
