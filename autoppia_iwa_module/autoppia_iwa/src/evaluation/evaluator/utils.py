# utils.py
import asyncio
import hashlib
from collections import defaultdict

import imageio
from io import BytesIO

from loguru import logger
from playwright.async_api import Page

from autoppia_iwa.src.data_generation.domain.classes import Task
from autoppia_iwa.src.data_generation.domain.tests_classes import BaseTaskTest
from autoppia_iwa.src.demo_webs.classes import BackendEvent, WebProject
from autoppia_iwa.src.demo_webs.demo_webs_service import BackendDemoWebService
from autoppia_iwa.src.evaluation.classes import EvaluationStats, EvaluatorConfig, Feedback, TestResult
from autoppia_iwa.src.evaluation.evaluator.feedback_generator import FeedbackGenerator
from autoppia_iwa.src.execution.actions.base import BaseAction
from autoppia_iwa.src.execution.classes import ActionExecutionResult, BrowserSnapshot
from autoppia_iwa.src.web_agents.random.agent import RandomClickerWebAgent

# ---------------------------------------------------------------------------------
# DISPLAY/REPORTING HELPERS
# ---------------------------------------------------------------------------------

def display_single_evaluation_summary(stats: EvaluationStats, debug_mode: bool = False):
    _ = stats.get_summary_dict()
    if debug_mode:
        return

    logger.info(f"\n{'-' * 60}")
    logger.info(f"Evaluation Results for Agent: {stats.web_agent_id}")
    logger.info(f"{'-' * 60}")
    logger.info(f"Task: {stats.task_id}")
    logger.info(f"Score: {stats.final_score:.2f} (Raw: {stats.raw_score:.2f}, Random: {stats.random_clicker_score:.2f})")
    logger.info(f"Tests Passed: {stats.tests_passed}/{stats.total_tests}")
    logger.info(f"Actions: {stats.action_count} ({', '.join(f'{k}: {v}' for k, v in stats.action_types.items())})")
    logger.info(f"{'-' * 40}")

    total_time = stats.total_time
    setup_pct = (stats.browser_setup_time / total_time * 100) if total_time else 0
    action_time = sum(stats.action_execution_times) if stats.action_execution_times else 0
    action_pct = (action_time / total_time * 100) if total_time else 0
    random_pct = (stats.random_clicker_time / total_time * 100) if total_time else 0
    test_pct = (stats.test_execution_time / total_time * 100) if total_time else 0

    logger.info(f"Time: {stats.total_time:.2f}s total")
    logger.info(f" - Browser Setup: {stats.browser_setup_time:.2f}s ({setup_pct:.1f}%)")
    logger.info(f" - Actions Execution: {action_time:.2f}s ({action_pct:.1f}%)")
    logger.info(f" - Test Execution: {stats.test_execution_time:.2f}s ({test_pct:.1f}%)")
    logger.info(f" - Random Evaluation: {stats.random_clicker_time:.2f}s ({random_pct:.1f}%)")

    if stats.action_execution_times:
        avg_time = sum(stats.action_execution_times) / len(stats.action_execution_times)
        max_time = max(stats.action_execution_times)
        logger.info(f"Action Time: {avg_time:.3f}s avg, {max_time:.3f}s max")

    if stats.had_errors:
        logger.error(f"Errors: {stats.error_message}")

    logger.info(f"{'-' * 60}")


def display_batch_evaluation_summary(task_id, evaluation_stats, debug_mode, action_type_timing, errors):
    if debug_mode or not evaluation_stats:
        return

    task_stats = [s for s in evaluation_stats if s.task_id == task_id]
    if not task_stats:
        return

    total_agents = len(task_stats)
    successful_agents = sum(1 for s in task_stats if not s.had_errors)
    avg_score = sum(s.final_score for s in task_stats) / max(1, total_agents)
    avg_time = sum(s.total_time for s in task_stats) / max(1, total_agents)

    agent_groups = defaultdict(list)
    for stat in task_stats:
        agent_id = stat.web_agent_id
        agent_type = agent_id.split("-")[0] if "-" in agent_id else agent_id
        agent_groups[agent_type].append(stat)

    logger.info(f"\n{'=' * 80}")
    logger.info(f"EVALUATION SUMMARY FOR TASK: {task_id}")
    logger.info(f"{'=' * 80}")
    logger.info(f"Total Agents: {total_agents}, Success Rate: {successful_agents}/{total_agents} ({successful_agents / total_agents * 100:.1f}%)")
    logger.info(f"Average Score: {avg_score:.4f}, Average Time: {avg_time:.2f}s")

    for agent_type, stats_list in agent_groups.items():
        avg_group_score = sum(s.final_score for s in stats_list) / max(1, len(stats_list))
        avg_group_time = sum(s.total_time for s in stats_list) / max(1, len(stats_list))

        logger.info(f"\n{'-' * 60}")
        logger.info(f"Web Agent ID: {agent_type} ({len(stats_list)} solutions)")
        logger.info(f"Average Score: {avg_group_score:.4f}, Average Time: {avg_group_time:.2f}s")

        all_action_times = []
        for s in stats_list:
            all_action_times.extend(s.action_execution_times)

        if all_action_times:
            avg_action_time = sum(all_action_times) / len(all_action_times)
            max_action_time = max(all_action_times)
            logger.info(f"Actions: {sum(s.action_count for s in stats_list)}, Avg Time: {avg_action_time:.3f}s, Max: {max_action_time:.3f}s")

        total_tests = stats_list[0].total_tests if stats_list else 0
        if total_tests > 0:
            tests_passed = [s.tests_passed for s in stats_list]
            avg_passed = sum(tests_passed) / len(tests_passed)
            logger.info(f"Tests Passed: {avg_passed:.1f}/{total_tests} on average")

    all_browser_setup = sum(s.browser_setup_time for s in task_stats)
    all_action_time = sum(sum(s.action_execution_times) for s in task_stats)
    all_test_time = sum(s.test_execution_time for s in task_stats)
    all_random_time = sum(s.random_clicker_time for s in task_stats)
    all_total_time = sum(s.total_time for s in task_stats)

    logger.info(f"\n{'-' * 60}")
    logger.info("TIMING BREAKDOWN (across all agents)")
    logger.info(f"Total Evaluation Time: {all_total_time:.2f}s")
    if all_total_time > 0:
        logger.info(f"Browser Setup: {all_browser_setup:.2f}s ({all_browser_setup / all_total_time * 100:.1f}%)")
        logger.info(f"Action Execution: {all_action_time:.2f}s ({all_action_time / all_total_time * 100:.1f}%)")
        logger.info(f"Test Execution: {all_test_time:.2f}s ({all_test_time / all_total_time * 100:.1f}%)")
        logger.info(f"Random Evaluation: {all_random_time:.2f}s ({all_random_time / all_total_time * 100:.1f}%)")

    if action_type_timing:
        logger.info(f"\n{'-' * 60}")
        logger.info("ACTION TYPE PERFORMANCE")
        for a_type, times in sorted(action_type_timing.items(), key=lambda x: sum(x[1]) / len(x[1]) if x[1] else 0, reverse=True):
            if times:
                avg_t = sum(times) / len(times)
                max_t = max(times)
                min_t = min(times)
                logger.info(f"{a_type}: {len(times)} actions, {avg_t:.3f}s avg ({min_t:.3f}s - {max_t:.3f}s)")

    if errors:
        logger.info(f"\n{'-' * 60}")
        logger.info(f"ERRORS ({len(errors)})")
        for i, error in enumerate(errors[:5]):
            logger.info(f"{i + 1}. {error}")
        if len(errors) > 5:
            logger.info(f"... and {len(errors) - 5} more errors")

    logger.info(f"{'=' * 80}")

# ---------------------------------------------------------------------------------
# TEST / FEEDBACK HELPERS
# ---------------------------------------------------------------------------------

async def run_tests(web_project: WebProject, task: Task, execution_history: list[ActionExecutionResult]) -> list[list[TestResult]]:
    test_runner = TestRunner(task.tests)
    total_iterations = len(execution_history)
    test_results_matrix: list[list[TestResult]] = []
    browser_snapshots = []
    for i, action_result in enumerate(execution_history):
        snapshot = action_result.browser_snapshot
        browser_snapshots.append(snapshot)

        test_results = await test_runner.run_tests(
            web_project=web_project,
            prompt=task.prompt,
            snapshot=snapshot,
            browser_snapshots=browser_snapshots,
            current_action_index=i,
            total_iterations=total_iterations,
        )
        test_results_matrix.append(test_results)

    return test_results_matrix


def generate_feedback(task: Task, execution_history: list[ActionExecutionResult], test_results_matrix: list[list[TestResult]]) -> Feedback:
    return FeedbackGenerator.generate_feedback(task_prompt=task.prompt, execution_history=execution_history, test_results_matrix=test_results_matrix)


def make_gif_from_screenshots(screenshots: list[bytes], duration: float = 0.5) -> str:
    """
    Accepts a list of screenshots as raw bytes and returns a base64-encoded GIF string.
    """
    gif_buffer = BytesIO()
    images = [imageio.imread(screenshot, format="png") for screenshot in screenshots]
    imageio.mimsave(gif_buffer, images, format="gif", duration=duration)
    gif_buffer.seek(0)
    return gif_buffer.getvalue().decode('latin1')  # or base64 if expected

# ---------------------------------------------------------------------------------
# ASYNC HELPERS
# ---------------------------------------------------------------------------------

async def log_progress(total_groups: int, interval: int = 10):
    try:
        while True:
            await asyncio.sleep(interval)
            completed = sum(1 for t in asyncio.all_tasks() if t.done() and "evaluate_group_with_semaphore" in str(t))
            logger.info(f"Progress: {completed}/{total_groups} groups ({completed / total_groups * 100:.0f}%)")
    except asyncio.CancelledError:
        pass


async def monitor_browser(web_project: WebProject, task_url: str, page: Page, web_agent_id: str, monitor_interval: float = 1.0):
    try:
        while not page.is_closed():
            await asyncio.sleep(monitor_interval)
    except asyncio.CancelledError:
        pass


async def get_random_clicker_performance(web_project: WebProject, task: Task, config: EvaluatorConfig, random_clicker_cache: dict[str, tuple[list[int], float]], backend_demo_webs_service: BackendDemoWebService, evaluate_in_browser_func):
    if config.cache_random_clicker_results and task.id in random_clicker_cache:
        if config.verbose_logging:
            logger.debug(f"Using cached random clicker results for task {task.id}")
        return random_clicker_cache[task.id]

    random_clicker = RandomClickerWebAgent(name="Random-clicker")
    task_solution = await random_clicker.solve_task(task=task)
    random_actions = task_solution.actions

    if not random_actions:
        return [], 0.0

    random_web_agent_id = f"random-clicker-{task.id}"
    random_execution_history, _ = await evaluate_in_browser_func(task, random_web_agent_id, random_actions, task.is_web_real)
    random_test_results = await run_tests(web_project, task, random_execution_history)

    passed_tests: list[int] = []
    random_score = 0.0
    if random_test_results and len(random_test_results[0]) > 0:
        num_tests = len(random_test_results[0])
        passed_count = 0
        for test_index in range(num_tests):
            for action_idx in range(len(random_test_results)):
                if random_test_results[action_idx][test_index].success:
                    passed_tests.append(test_index)
                    passed_count += 1
                    break
        if num_tests > 0:
            random_score = passed_count / num_tests

    if config.cache_random_clicker_results:
        random_clicker_cache[task.id] = (passed_tests, random_score)

    return passed_tests, random_score


def hash_actions(actions: list[BaseAction]) -> str:
    try:
        action_repr = "|".join(str(a.model_dump()) for a in actions)
        return hashlib.sha256(action_repr.encode()).hexdigest()
    except Exception:
        logger.error("Error generating hash for actions.")
        return ""


def initialize_test_results_matrix(task: Task, num_actions: int):
    num_rows = num_actions if num_actions else 1
    test_results_matrix = []
    for _ in range(num_rows):
        row = []
        for test in task.tests:
            extra_data = {key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}}
            row.append(TestResult(success=False, extra_data=extra_data))
        test_results_matrix.append(row)
    return test_results_matrix

# ---------------------------------------------------------------------------------
# TEST RUNNER CLASS
# ---------------------------------------------------------------------------------

class TestRunner:
    def __init__(self, tests: list[BaseTaskTest]):
        self.tests = tests

    async def run_tests(self, web_project: WebProject, prompt: str, snapshot: BrowserSnapshot, browser_snapshots: list[BrowserSnapshot], current_action_index: int, total_iterations: int) -> list[TestResult]:
        snapshot_results = []
        for test in self.tests:
            success = await test.execute_test(web_project, current_action_index, prompt, snapshot, browser_snapshots, total_iterations)
            test_result = TestResult(success=success, extra_data={key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}})
            snapshot_results.append(test_result)
        return snapshot_results

    async def run_partial_tests(self, web_project: WebProject, prompt: str, snapshot: BrowserSnapshot, browser_snapshots: list[BrowserSnapshot], current_action_index: int | None = None, total_iterations: int | None = None) -> list[TestResult]:
        snapshot_results = []
        for test in self.tests:
            success = await test.execute_test(web_project, current_action_index, prompt, snapshot, browser_snapshots, total_iterations)
            test_result = TestResult(success=success, extra_data={key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}})
            snapshot_results.append(test_result)
        return snapshot_results

    # async def run_global_tests(self, backend_events: list[BackendEvent] | None = None) -> list[TestResult]:
    #     snapshot_results = []
    #     for test in self.tests:
    #         success = await test.execute_global_test(backend_events=backend_events)
    #         test_result = TestResult(success=success, extra_data={key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}})
    #         snapshot_results.append(test_result)
    #     return snapshot_results
