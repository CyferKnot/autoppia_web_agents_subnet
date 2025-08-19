import asyncio
import contextlib
import time
from collections import defaultdict
from datetime import datetime, timezone

from loguru import logger
from playwright.async_api import ViewportSize, async_playwright

from autoppia_iwa.config.config import EVALUATOR_HEADLESS
from autoppia_iwa.src.data_generation.domain.classes import BrowserSpecification, Task
from autoppia_iwa.src.demo_webs.classes import WebProject
from autoppia_iwa.src.execution.classes import BrowserSnapshot
from autoppia_iwa.src.demo_webs.demo_webs_service import BackendDemoWebService
from autoppia_iwa.src.evaluation.classes import EvaluationResult, EvaluationStats, EvaluatorConfig
from autoppia_iwa.src.evaluation.evaluator.utils import (
    display_single_evaluation_summary,
    generate_feedback,
    get_random_clicker_performance,
    hash_actions,
    initialize_test_results_matrix,
    log_progress,
    make_gif_from_screenshots,
    # run_global_tests,
)
from autoppia_iwa.src.evaluation.evaluator.test_runner import TestRunner
from autoppia_iwa.src.evaluation.interfaces import IEvaluator
from autoppia_iwa.src.execution.actions.base import BaseAction
from autoppia_iwa.src.execution.browser_executor import PlaywrightBrowserExecutor
from autoppia_iwa.src.execution.classes import ActionExecutionResult
from autoppia_iwa.src.shared.log_writer import log_jsonl
from autoppia_iwa.src.web_agents.classes import TaskSolution


class ConcurrentEvaluator(IEvaluator):
    def __init__(self, web_project: WebProject, config: EvaluatorConfig):
        self.config = config
        self._random_clicker_cache: dict[str, tuple[list[int], float]] = {}
        self.total_evaluation_time = 0.0
        self.evaluation_count = 0
        self.web_project = web_project
        self.backend_demo_webs_service = BackendDemoWebService(web_project=web_project)

        # Statistics collection
        self.evaluation_stats: list[EvaluationStats] = []
        self.action_type_timing = defaultdict(list)
        self.errors: list[str] = []

        if not self.config.verbose_logging:
            logger.remove()
            logger.add(
                lambda msg: print(msg, end=""),
                level="WARNING" if self.config.debug_mode else "INFO",
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
            )

    async def evaluate_single_task_solution(self, task: Task, task_solution: TaskSolution) -> EvaluationResult:
        try:
            logger.info(f"Evaluating Single task solution for task {task.id}...")
            await self.backend_demo_webs_service.reset_database()
            result = await self._evaluate_single_task_solution(task, task_solution)

            if result.stats:
                display_single_evaluation_summary(result.stats, debug_mode=self.config.debug_mode)
                self.evaluation_stats.append(result.stats)

            return result
        finally:
            if self.backend_demo_webs_service:
                await self.backend_demo_webs_service.close()

    async def evaluate_task_solutions(self, task: Task, task_solutions: list[TaskSolution]) -> list[EvaluationResult]:
        try:
            logger.info(f"Evaluating {len(task_solutions)} solutions for task {task.id}...")
            await self.backend_demo_webs_service.reset_database()
            results = await self._group_and_evaluate_task_solutions(task, task_solutions)

            for r in results:
                if r and r.stats:
                    self.evaluation_stats.append(r.stats)

            return results
        finally:
            if self.backend_demo_webs_service:
                await self.backend_demo_webs_service.close()

    async def _evaluate_single_task_solution(self, task: Task, task_solution: TaskSolution) -> EvaluationResult:
        actions = task_solution.actions
        web_agent_id = task_solution.web_agent_id
        is_web_real = task.is_web_real

        stats = EvaluationStats(
            web_agent_id=web_agent_id,
            task_id=task.id,
            action_count=len(actions),
            start_time=time.time(),
        )

        for action in actions:
            stats.action_types[action.type] = stats.action_types.get(action.type, 0) + 1

        if not actions:
            stats.had_errors = True
            stats.error_message = "No actions provided"
            stats.total_time = time.time() - stats.start_time
            test_results_matrix = initialize_test_results_matrix(task, 0)

            log_jsonl({
                "event": "evaluation_result",
                "task_id": str(task.id),
                "web_agent_id": web_agent_id,
                "score": {"raw": 0, "final": 0, "random_clicker": 0},
                "tests_passed": 0,
                "total_tests": 0,
                "action_count": 0,
                "actions": [],
                "error": "No actions provided",
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

            return EvaluationResult(
                web_agent_id=web_agent_id,
                final_score=0,
                raw_score=0,
                random_clicker_score=0,
                test_results_matrix=test_results_matrix,
                feedback=None,
                execution_history=[],
                random_clicker_passed_tests_indexes=[],
                evaluation_time=0.1,
                stats=stats,
                gif_recording="",
            )

        logger.info(f"Evaluating real actions for web_agent_id={web_agent_id}, Task {task.id}...")
        evaluation_gif = ""
        try:
            browser_execution_start = time.time()
            stats.browser_setup_time = 0  # Assume immediate for now

            execution_history, action_execution_times = await self._evaluate_in_browser(task, web_agent_id, actions, is_web_real)

            snapshots = [h.browser_snapshot for h in execution_history if getattr(h, "browser_snapshot", None)]

            # Ensure at least ONE final snapshot even if history is empty
            if not snapshots:
                try:
                    # If you have a page handle here, take one last snapshot
                    # Otherwise, modify _evaluate_in_browser to always return at least one snapshot.
                    page_html = await self.backend_demo_webs_service.get_current_html(web_agent_id)
                    snapshots = [BrowserSnapshot(current_html=page_html)]
                except Exception:
                    snapshots = []

            backend_events = await self.backend_demo_webs_service.get_backend_events(web_agent_id)

            # Make artifacts available on the project as a fallback
            # self.web_project.snapshots = snapshots
            # self.web_project.backend_events = backend_events


            if self.config.should_record_gif and execution_history:
                screenshots = [execution_history[0].browser_snapshot.screenshot_before] + [h.browser_snapshot.screenshot_after for h in execution_history]
                evaluation_gif = make_gif_from_screenshots(screenshots) if screenshots else ""

            stats.action_execution_times = action_execution_times

            test_start_time = time.time()
            backend_events = await self.backend_demo_webs_service.get_backend_events(web_agent_id)

            # test_results_matrix = await run_global_tests(task, backend_events=backend_events)
            # Build test runner and run global tests
            test_runner = TestRunner(tests=task.tests, web_project=self.web_project)
            test_results_matrix = await test_runner.run_global_tests(
                web_project=self.web_project,
                backend_events=backend_events,
                snapshots=[h.browser_snapshot for h in execution_history]
            )
            stats.test_execution_time = time.time() - test_start_time

            raw_score = 0.0
            tests_passed_count = 0
            num_tests = 0

            if test_results_matrix and len(test_results_matrix[0]) > 0:
                num_tests = len(test_results_matrix[0])
                stats.total_tests = num_tests
                for i in range(num_tests):
                    if any(row[i].success for row in test_results_matrix):
                        tests_passed_count += 1
                raw_score = tests_passed_count / num_tests if num_tests > 0 else 0

            stats.tests_passed = tests_passed_count
            stats.raw_score = raw_score

            # Optional: random clicker comparison
            random_clicker_score = 0.0
            random_clicker_passed = []
            if self.config.normalize_score_with_random_clicker:
                random_clicker_passed, random_clicker_score = await get_random_clicker_performance(
                    web_project=self.web_project,
                    task=task,
                    config=self.config,
                    random_clicker_cache=self._random_clicker_cache,
                    backend_demo_webs_service=self.backend_demo_webs_service,
                    evaluate_in_browser_func=self._evaluate_in_browser,
                )
            stats.random_clicker_score = random_clicker_score

            final_score = raw_score
            if self.config.normalize_score_with_random_clicker and num_tests > 0:
                final_score = max(0, raw_score - random_clicker_score)
                if self.config.normalize_scores and random_clicker_score < 1.0:
                    final_score /= (1.0 - random_clicker_score)

            stats.final_score = final_score
            stats.total_time = time.time() - stats.start_time

            feedback = generate_feedback(task, execution_history, test_results_matrix)

            log_jsonl({
                "event": "evaluation_result",
                "task_id": str(task.id),
                "web_agent_id": web_agent_id,
                "score": {
                    "raw": raw_score,
                    "final": final_score,
                    "random_clicker": random_clicker_score
                },
                "tests_passed": tests_passed_count,
                "total_tests": num_tests,
                "action_count": len(actions),
                "actions": [a.model_dump() for a in actions],
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

            return EvaluationResult(
                web_agent_id=web_agent_id,
                final_score=1 if final_score >= 0.25 else final_score,
                raw_score=raw_score,
                random_clicker_score=random_clicker_score,
                test_results_matrix=test_results_matrix,
                feedback=feedback,
                execution_history=execution_history,
                random_clicker_passed_tests_indexes=random_clicker_passed,
                evaluation_time=stats.total_time,
                stats=stats,
                gif_recording=evaluation_gif,
            )

        except Exception as e:
            stats.had_errors = True
            stats.error_message = str(e)
            stats.total_time = time.time() - stats.start_time

            logger.error(f"[EVAL ERROR] Task {task.id} | Agent {web_agent_id} | Exception: {str(e)}")

            return EvaluationResult(
                web_agent_id=web_agent_id,
                final_score=0,
                raw_score=0,
                random_clicker_score=0,
                test_results_matrix=initialize_test_results_matrix(task, len(actions)),
                feedback=None,
                execution_history=[],
                random_clicker_passed_tests_indexes=[],
                evaluation_time=0,
                stats=stats,
                gif_recording=evaluation_gif,
            )

    # _group_and_evaluate_task_solutions and _evaluate_in_browser remain unchanged from your working copy

    # NOTE: You should paste in your versions of _group_and_evaluate_task_solutions and _evaluate_in_browser here to complete the merge.

    async def _evaluate_in_browser(self, task: Task, web_agent_id: str, actions: list[BaseAction], is_web_real: bool) -> tuple[list[ActionExecutionResult], list[float]]:
        """
        Executes all actions in a Playwright browser context and returns the results + times.
        """
        action_execution_times: list[float] = []
        action_results: list[ActionExecutionResult] = []

        async with async_playwright() as playwright:
            browser, context = None, None
            try:
                browser = await playwright.chromium.launch(headless=EVALUATOR_HEADLESS)
                context = await browser.new_context(extra_http_headers={"X-WebAgent-Id": web_agent_id})
                context.set_default_timeout(self.config.browser_timeout)
                page = await context.new_page()

                browser_executor = PlaywrightBrowserExecutor(BrowserSpecification(), page, self.backend_demo_webs_service)
                for i, action in enumerate(actions):
                    start_time_action = time.time()
                    try:
                        result = await browser_executor.execute_single_action(action, web_agent_id, iteration=i, is_web_real=is_web_real)
                        action_results.append(result)
                        elapsed = time.time() - start_time_action
                        action_execution_times.append(elapsed)

                        self.action_type_timing[action.type].append(elapsed)

                        # Optional pause between actions
                        if i < len(actions) - 1 and self.config.task_delay_in_seconds > 0:
                            await asyncio.sleep(self.config.task_delay_in_seconds)

                    except Exception as e:
                        logger.error(f"Action {i + 1}/{len(actions)} failed: {e}")
                        elapsed = time.time() - start_time_action
                        action_execution_times.append(elapsed)

                        break

                return action_results, action_execution_times

            except Exception as e:
                logger.error(f"Browser evaluation error: {e}")
                return [], []
            finally:
                if context:
                    await context.close()
                if browser:
                    await browser.close()


    async def _group_and_evaluate_task_solutions(self, task: Task, task_solutions: list[TaskSolution]) -> list[EvaluationResult]:
        """
        Groups identical solutions by hashing their actions, evaluates them, and clones results.
        """
        start_time = time.time()
        # We create a final array of results aligned with the original list
        final_results: list[EvaluationResult | None] = [None] * len(task_solutions)

        # Group according to HASH of actions
        grouped_indices = defaultdict(list)
        if self.config.enable_grouping_tasks:
            for idx, solution in enumerate(task_solutions):
                hash_key = hash_actions(solution.actions)
                grouped_indices[hash_key].append(idx)
            if self.config.verbose_logging:
                logger.info(f"Grouped {len(task_solutions)} solutions into {len(grouped_indices)} groups")
        else:
            for idx, solution in enumerate(task_solutions):
                unique_hash = hash_actions(solution.actions) + f"_{idx}"
                grouped_indices[unique_hash].append(idx)

        for key, g_indices in grouped_indices.items():
            logger.info(f"[DEBUG] Group key={key}, indices={g_indices}, web_agent_ids={[task_solutions[i].web_agent_id for i in g_indices]}")

        # Shuffle grouped tasks for random evaluation order
        grouped_task_list = list(grouped_indices.values())
        # random.shuffle(grouped_task_list)

        semaphore = asyncio.Semaphore(self.config.chunk_size)
        tasks = [self._evaluate_group_with_semaphore(task, task_solutions, group_indices, final_results, semaphore) for group_indices in grouped_task_list]

        # If large, log minimal progress in background
        progress_tracker = asyncio.create_task(log_progress(len(tasks), interval=10)) if len(tasks) > 5 and self.config.verbose_logging else None

        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Cancel progress tracker if used
        if progress_tracker:
            progress_tracker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await progress_tracker

        for item in raw_results:
            if isinstance(item, Exception):
                self.errors.append(str(item))
                if self.config.verbose_logging:
                    logger.error(f"Evaluation error: {item}")

        elapsed = time.time() - start_time
        self.total_evaluation_time += elapsed

        return final_results