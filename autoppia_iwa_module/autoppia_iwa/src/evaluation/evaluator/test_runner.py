from autoppia_iwa.src.data_generation.domain.tests_classes import BaseTaskTest
from autoppia_iwa.src.demo_webs.classes import BackendEvent, WebProject
from autoppia_iwa.src.evaluation.classes import TestResult
from autoppia_iwa.src.execution.classes import BrowserSnapshot


class TestRunner:
    def __init__(self, tests: list[BaseTaskTest], web_project: WebProject):
        self.tests = tests
        self.web_project = web_project

    async def run_tests(
        self,
        web_project: WebProject,
        prompt: str,
        snapshot: BrowserSnapshot,
        browser_snapshots: list[BrowserSnapshot],
        current_action_index: int,
        total_iterations: int,
    ) -> list[TestResult]:
        """
        Run all tests for a single snapshot (after a single action).

        Args:
            web_project: The web project being tested.
            prompt: The task prompt.
            snapshot: The current browser snapshot.
            browser_snapshots: All browser snapshots up to the current one.
            current_action_index: Index of the current action.
            total_iterations: Total number of iterations in the test process.

        Returns:
            List[TestResult]: Results of all tests for the current snapshot.
        """
        snapshot_results = []
        for test in self.tests:
            success = await test.execute_test(
                web_project=web_project,
                current_iteration=current_action_index,
                prompt=prompt,
                snapshot=snapshot,
                browser_snapshots=browser_snapshots,
                total_iterations=total_iterations,
            )
            test_result = TestResult(
                success=success,
                extra_data={key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}},
            )
            snapshot_results.append(test_result)

        return snapshot_results

    async def run_partial_tests(
        self,
        web_project: WebProject,
        prompt: str,
        snapshot: BrowserSnapshot,
        browser_snapshots: list[BrowserSnapshot],
        current_action_index: int | None = None,
        total_iterations: int | None = None,
    ) -> list[TestResult]:
        """
        Run all tests for a partial snapshot (can handle missing indices).
        """
        snapshot_results = []
        for test in self.tests:
            success = await test.execute_test(
                web_project=web_project,
                current_iteration=current_action_index,
                prompt=prompt,
                snapshot=snapshot,
                browser_snapshots=browser_snapshots,
                total_iterations=total_iterations,
            )
            test_result = TestResult(
                success=success,
                extra_data={key: value for key, value in test.model_dump().items() if key not in {"description", "test_type"}},
            )
            snapshot_results.append(test_result)

        return snapshot_results

    async def run_global_tests(
        self,
        web_project: WebProject,
        backend_events: list[BackendEvent] | None = None,
        snapshots: list[BrowserSnapshot] | None = None,
    ) -> list[list[TestResult]]:
        # Fallbacks for older tests/utilities
        if snapshots is None:
            snapshots = getattr(web_project, "snapshots", None)
        if backend_events is None:
            backend_events = getattr(web_project, "backend_events", None)

        # Normalize to lists
        snapshots = snapshots or []
        backend_events = backend_events or []

        results_row = []
        for test in self.tests:
            try:
                # New-style signature
                res = await test.execute_global_test(
                    web_project=web_project,
                    backend_events=backend_events,
                    snapshots=snapshots,
                )
            except TypeError:
                # Back-compat: older tests without keyword args
                res = await test.execute_global_test(web_project, backend_events, snapshots)

            tr = TestResult(success=bool(res.get("success")), extra_data=res)
            results_row.append(tr)

        return [results_row]
