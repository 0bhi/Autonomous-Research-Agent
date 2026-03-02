"""Temporal workflow for research orchestration"""

from temporalio import workflow
from temporalio.common import RetryPolicy
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import os

from src.orchestration.state import ResearchState
from src.orchestration.engine import OrchestrationEngine
from src.orchestration.input_builder import AgentInputBuilder
from src.security.flag_manager import SecurityFlagManager
from . import activities

# Workflow constants
MAX_HEAL_ATTEMPTS = int(os.getenv("MAX_HEAL_ATTEMPTS", "3"))
MIN_RETRIEVAL_CONFIDENCE = float(os.getenv("MIN_RETRIEVAL_CONFIDENCE", "0.6"))
MAX_RE_SEARCH_ATTEMPTS = int(os.getenv("MAX_RE_SEARCH_ATTEMPTS", "2"))


@workflow.defn
class ResearchWorkflow:
    """Research workflow with deterministic orchestration"""

    @workflow.query
    def get_current_state(self) -> Dict[str, Any]:
        """Return current research state for API/job status."""
        return getattr(self, "_current_state", {})

    @workflow.query
    def get_metrics(self) -> Dict[str, Any]:
        """Return current metrics for API/job status."""
        return getattr(self, "_metrics", {})

    @workflow.run
    async def run(
        self,
        query: str,
        user_id: str,
        max_cost: float = 100.0,
        max_steps: int = 50,
        max_runtime_minutes: int = 60,
    ) -> str:
        """Run research workflow"""
        job_id = workflow.info().workflow_id
        workflow.logger.info("Workflow started (job_id=%s, query=%s)", job_id, query[:80] + "..." if len(query) > 80 else query)

        # Initialize state (workflows cannot use __init__, use local variables)
        state: ResearchState = ResearchState(query=query, user_id=user_id, step_count=0)
        state_version_counter: int = 0  # Workflow-controlled, deterministic
        healing_attempts: Dict[str, int] = {}  # Per-agent retry tracking
        start_time: datetime = workflow.info().start_time

        # Queryable state for get_current_state / get_metrics (set deterministically in run)
        self._start_time = start_time
        self._max_steps = max_steps
        self._current_state = {}
        self._metrics = {}
        self._sync_queryable_state(state, job_id)

        # Persist initial state (deterministic version)
        workflow.logger.info("Persisting initial state snapshot (job_id=%s, version=%s)", job_id, state_version_counter)
        await workflow.execute_activity(
            activities.save_state_snapshot,
            args=(str(job_id), state.model_dump(), state_version_counter),
            start_to_close_timeout=timedelta(seconds=30),
        )
        state_version_counter += 1
        workflow.logger.info("Initial state snapshot saved (job_id=%s)", job_id)

        # Orchestration loop in workflow
        engine = OrchestrationEngine()
        input_builder = AgentInputBuilder()
        flag_manager = SecurityFlagManager()

        while not engine.should_terminate(state):
            workflow.logger.info(
                "Loop iteration: step_count=%s, should_terminate=%s (job_id=%s)",
                state.step_count,
                engine.should_terminate(state),
                job_id,
            )
            # Guardrails check
            if not self._check_guardrails(state, start_time, max_cost, max_steps, max_runtime_minutes):
                workflow.logger.warn("Guardrails triggered, terminating (job_id=%s)", job_id)
                break

            # Select next agent
            next_agent = engine.select_next_agent(state)
            workflow.logger.info("Selected next agent: %s (job_id=%s)", next_agent or "(none)", job_id)
            if not next_agent:
                workflow.logger.info("No next agent; exiting loop (job_id=%s)", job_id)
                break

            # Build minimal input (thread job_id for Qdrant isolation)
            agent_input = input_builder.build_agent_input(state, next_agent, job_id=str(job_id))
            workflow.logger.info("Calling execute_agent_activity for agent=%s (job_id=%s)", next_agent, job_id)
            # Execute agent as separate activity (use workflow.uuid4() for determinism)
            step_id = str(workflow.uuid4())
            agent_result = await workflow.execute_activity(
                activities.execute_agent_activity,
                args=(job_id, step_id, next_agent, agent_input.model_dump()),
                start_to_close_timeout=timedelta(minutes=30),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            workflow.logger.info("execute_agent_activity returned for agent=%s (job_id=%s)", next_agent, job_id)

            # Validate output (agent-aware)
            workflow.logger.info("Calling validate_agent_output for agent=%s (job_id=%s)", next_agent, job_id)
            validation_result = await workflow.execute_activity(
                activities.validate_agent_output,
                args=(next_agent, agent_result),
                start_to_close_timeout=timedelta(minutes=2),
            )
            workflow.logger.info(
                "validate_agent_output returned: is_valid=%s for agent=%s (job_id=%s)",
                validation_result.get("is_valid"),
                next_agent,
                job_id,
            )

            # Self-healing if needed (with retry cap)
            if not validation_result["is_valid"]:
                agent_name = next_agent
                if agent_name not in healing_attempts:
                    healing_attempts[agent_name] = 0

                if healing_attempts[agent_name] < MAX_HEAL_ATTEMPTS:
                    healing_attempts[agent_name] += 1
                    workflow.logger.info("Calling self_heal_agent_output for agent=%s attempt=%s (job_id=%s)", agent_name, healing_attempts[agent_name], job_id)
                    agent_result = await workflow.execute_activity(
                        activities.self_heal_agent_output,
                        args=(next_agent, agent_result, validation_result),
                        start_to_close_timeout=timedelta(minutes=5),
                    )
                    workflow.logger.info("Calling validate_agent_output (re-validate) for agent=%s (job_id=%s)", next_agent, job_id)
                    # Re-validate
                    validation_result = await workflow.execute_activity(
                        activities.validate_agent_output,
                        args=(next_agent, agent_result),
                        start_to_close_timeout=timedelta(minutes=2),
                    )
                else:
                    workflow.logger.error(
                        "Max healing attempts reached for %s (job_id=%s)", agent_name, job_id
                    )

            # Check retrieval quality (if RAG agent)
            re_search_triggered = False
            if next_agent == "rag" and validation_result["is_valid"]:
                retrieved_context = agent_result.get("output", {}).get(
                    "retrieved_context", []
                )
                if retrieved_context:
                    retrieval_quality = await workflow.execute_activity(
                        activities.score_retrieval_quality,
                        args=(retrieved_context, state.query),
                        start_to_close_timeout=timedelta(seconds=30),
                    )

                    workflow.logger.info("Retrieval quality: confidence=%s (job_id=%s)", retrieval_quality["confidence"], job_id)
                    if retrieval_quality["confidence"] < MIN_RETRIEVAL_CONFIDENCE:
                        if state.re_search_attempts < MAX_RE_SEARCH_ATTEMPTS:
                            workflow.logger.warn(
                                "Low retrieval quality (attempt %s/%s), triggering re-search (job_id=%s)",
                                state.re_search_attempts + 1,
                                MAX_RE_SEARCH_ATTEMPTS,
                                job_id,
                            )

                            current_urls = [r.url for r in state.search_results]
                            for url in current_urls:
                                if url not in state.seen_urls:
                                    state.seen_urls.append(url)

                            new_search_results = await workflow.execute_activity(
                                activities.re_search_activity,
                                args=(state.query, state.subtasks, state.seen_urls),
                                start_to_close_timeout=timedelta(minutes=5),
                            )

                            from src.orchestration.state import SearchResult

                            state.search_results = [
                                SearchResult(
                                    title=r.get("title", ""),
                                    url=r.get("url", ""),
                                    snippet=r.get("snippet", ""),
                                )
                                for r in new_search_results
                            ]

                            state.re_search_attempts += 1
                            re_search_triggered = True

                            workflow.logger.info(
                                "Re-search done: %s new results, state reset for scraper+rag re-run (job_id=%s)",
                                len(new_search_results),
                                job_id,
                            )
                        else:
                            workflow.logger.warn(
                                "Low retrieval quality but max re-search attempts (%s) reached, continuing with best-effort data (job_id=%s)",
                                MAX_RE_SEARCH_ATTEMPTS,
                                job_id,
                            )

            # Update state deterministically
            workflow.logger.info("Updating state after agent=%s (job_id=%s)", next_agent, job_id)
            state = self._update_state_deterministically(
                state, next_agent, agent_result, validation_result
            )
            state.step_count += 1

            # Clear after state update so _update_state_deterministically
            # doesn't overwrite with the bad RAG output
            if re_search_triggered:
                state.scraped_content = {}
                state.retrieved_context = []
            workflow.logger.info("State updated: step_count=%s (job_id=%s)", state.step_count, job_id)

            # Deduplicate security flags
            security_flags = [
                type("SecurityFlag", (), f) for f in agent_result.get("security_flags", [])
            ]
            new_summary = flag_manager.create_summary(security_flags)
            state.security_flags_summary = flag_manager.merge_summaries(
                state.security_flags_summary, new_summary
            )

            # Persist state snapshot (deterministic version)
            workflow.logger.info("Calling save_state_snapshot (version=%s) (job_id=%s)", state_version_counter, job_id)
            await workflow.execute_activity(
                activities.save_state_snapshot,
                args=(str(job_id), state.model_dump(), state_version_counter),
                start_to_close_timeout=timedelta(seconds=30),
            )
            state_version_counter += 1  # Deterministic increment
            workflow.logger.info("save_state_snapshot completed (job_id=%s)", job_id)

            # Update queryable state for get_current_state / get_metrics
            self._sync_queryable_state(state, job_id)

            # Persist execution trace (external)
            step = {
                "step_id": step_id,
                "agent_name": next_agent,
                "input": agent_input.model_dump(),
                "output": agent_result.get("output", {}),
                "timestamp": workflow.now().isoformat(),
                "duration": agent_result.get("duration", 0.0),
                "status": "success" if validation_result["is_valid"] else "partial",
            }
            workflow.logger.info("Calling record_execution_trace for step_id=%s agent=%s (job_id=%s)", step_id, next_agent, job_id)
            await workflow.execute_activity(
                activities.record_execution_trace,
                args=(str(job_id), step),
                start_to_close_timeout=timedelta(seconds=30),
            )
            workflow.logger.info("record_execution_trace completed (job_id=%s)", job_id)

            # Persist audit log with full security flags
            workflow.logger.info("Calling log_audit_entry for step_id=%s (job_id=%s)", step_id, job_id)
            await workflow.execute_activity(
                activities.log_audit_entry,
                args=(
                    str(job_id),
                    step_id,
                    "agent_execution",
                    agent_result,
                    agent_result.get("security_flags", []),
                ),
                start_to_close_timeout=timedelta(seconds=30),
            )
            workflow.logger.info("log_audit_entry completed; end of loop iteration (job_id=%s)", job_id)

        # Mark as complete
        workflow.logger.info("Orchestration loop finished; marking complete (job_id=%s)", job_id)
        state.is_complete = True
        self._sync_queryable_state(state, job_id)

        # Record aggregated cost/tokens once for this job (dashboard usage)
        try:
            total_tokens = getattr(state, "total_tokens", 0)
            await workflow.execute_activity(
                activities.record_job_cost,
                args=(str(job_id), int(total_tokens), float(state.cost)),
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=1),
            )
        except Exception as e:
            workflow.logger.warn("record_job_cost activity failed (job_id=%s): %s", job_id, e)

        # Generate PDF
        if state.report:
            workflow.logger.info("Generating PDF (job_id=%s)", job_id)
            citations_data = [c.model_dump() for c in state.citations]
            pdf_path = await workflow.execute_activity(
                activities.generate_pdf,
                args=(str(job_id), state.report, citations_data),
                start_to_close_timeout=timedelta(minutes=5),
            )
            workflow.logger.info("PDF generated: %s (job_id=%s)", pdf_path, job_id)
            self._sync_queryable_state(state, job_id)
        else:
            workflow.logger.info("No report to generate PDF (job_id=%s)", job_id)

        # Update DB job status so list shows completed
        workflow.logger.info("Updating job status to completed (job_id=%s)", job_id)
        await workflow.execute_activity(
            activities.update_job_status,
            args=(str(job_id), "completed"),
            start_to_close_timeout=timedelta(seconds=30),
        )
        workflow.logger.info("Workflow finished successfully (job_id=%s)", job_id)
        return str(job_id)

    def _sync_queryable_state(self, state: ResearchState, job_id: str) -> None:
        """Update queryable state and metrics for workflow queries (deterministic)."""
        state_dict = state.model_dump()
        # Frontend expects report_id for PDF download; report is keyed by job_id
        if state.report:
            state_dict["report_id"] = str(job_id)
        self._current_state = state_dict

        elapsed = 0.0
        if self._start_time:
            elapsed = (workflow.now() - self._start_time).total_seconds()
        self._metrics = {
            "is_complete": state.is_complete,
            "current_step": state.step_count,
            "max_steps": self._max_steps,
            "total_cost": state.cost,
            "total_tokens": getattr(state, "total_tokens", 0),
            "elapsed_time": elapsed,
        }

    def _check_guardrails(
        self, state: ResearchState, start_time: datetime, max_cost: float, max_steps: int, max_runtime_minutes: int
    ) -> bool:
        """Check all guardrails - must be deterministic"""
        # Cost guardrail
        if state.cost > max_cost:
            workflow.logger.warn(
                f"Cost guardrail triggered: {state.cost} > {max_cost}"
            )
            return False

        # Step count guardrail
        if state.step_count >= max_steps:
            workflow.logger.warn(
                f"Step count guardrail triggered: {state.step_count} >= {max_steps}"
            )
            return False

        # Runtime guardrail
        if start_time:
            runtime_minutes = (
                workflow.now() - start_time
            ).total_seconds() / 60
            if runtime_minutes > max_runtime_minutes:
                workflow.logger.warn(
                    f"Runtime guardrail triggered: {runtime_minutes} > {max_runtime_minutes}"
                )
                return False

        return True

    def _update_state_deterministically(
        self,
        state: ResearchState,
        agent: str,
        result: Dict[str, Any],
        validation: Dict[str, Any],
    ) -> ResearchState:
        """Update state in deterministic order"""
        # Create new state object (immutable update)
        new_state = state.model_copy(deep=True)

        output = result.get("output", {})

        # Update based on agent type (deterministic order)
        if agent == "planner":
            subtasks = output.get("subtasks", [])
            # Fallback: if planner returns no subtasks (e.g. API error), use query so pipeline can advance
            if not subtasks and state.query:
                subtasks = [state.query.strip()]
                workflow.logger.warn(
                    "Planner returned no subtasks; using query as single fallback subtask"
                )
            new_state.subtasks = subtasks
        elif agent == "search":
            from src.orchestration.state import SearchResult

            new_state.search_results = [
                SearchResult(**r) for r in output.get("search_results", [])
            ]
        elif agent == "scraper":
            new_state.scraped_content.update(output.get("scraped_content", {}))
            for url in output.get("scraped_content", {}).keys():
                if url not in new_state.seen_urls:
                    new_state.seen_urls.append(url)
        elif agent == "rag":
            from src.orchestration.state import Document

            new_state.retrieved_context = [
                Document(**d) for d in output.get("retrieved_context", [])
            ]
        elif agent == "writer":
            new_state.report = output.get("report", "")
            new_state.writer_iterations = getattr(new_state, "writer_iterations", 0) + 1
            new_state.evaluation = None
            from src.orchestration.state import Citation

            new_state.citations = [
                Citation(**c) for c in output.get("citations", [])
            ]
        elif agent == "critic":
            from src.orchestration.state import Evaluation

            eval_data = output.get("evaluation", {})
            if eval_data:
                new_state.evaluation = Evaluation(**eval_data)

        # Update cost
        new_state.cost += result.get("cost", 0.0)

        # Update token usage (if provided by agent)
        meta = result.get("metadata") or {}
        try:
            tokens = int(meta.get("total_tokens") or 0)
        except (TypeError, ValueError):
            tokens = 0
        if tokens > 0:
            # total_tokens is a simple counter across all LLM calls in the workflow
            new_state.total_tokens = getattr(new_state, "total_tokens", 0) + tokens

        # Update current agent
        new_state.current_agent = agent

        return new_state

