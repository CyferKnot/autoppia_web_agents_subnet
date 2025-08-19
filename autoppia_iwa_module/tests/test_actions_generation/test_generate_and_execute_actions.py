import asyncio
import unittest
import os

from autoppia_iwa.src.bootstrap import AppBootstrap
from autoppia_iwa.src.data_generation.domain.classes import Task
from autoppia_iwa.src.data_generation.domain.tests_classes import BaseTaskTest, FindInHtmlTest
from autoppia_iwa.src.demo_webs.config import demo_web_projects
from autoppia_iwa.src.demo_webs.utils import initialize_demo_webs_projects
from autoppia_iwa.src.evaluation.classes import EvaluatorConfig
from autoppia_iwa.src.evaluation.evaluator.evaluator import ConcurrentEvaluator
from autoppia_iwa.src.execution.actions.base import BaseAction, Selector, SelectorType
from autoppia_iwa.src.web_agents.classes import TaskSolution
from autoppia_iwa.src.web_agents.my_miner_class import MyMinerClass


class TestActionGenerationAndEvaluation(unittest.TestCase):
    """
    Unit tests for action generation and evaluation using MyMinerClass.
    """

    @classmethod
    def setUpClass(cls):
        """
        Set up shared resources for the test class.
        """
        cls.app_bootstrap = AppBootstrap()
        cls.llm_service = cls.app_bootstrap.container.llm_service()
        cls.web_agent = MyMinerClass(llm_service=cls.llm_service)
        cls.task = cls._initialize_task()
        cls.web_agent_id = "miner_123"
        cls.loop = asyncio.get_event_loop()

    @staticmethod
    def _initialize_task():
        """
        Initializes and returns a Task instance with realistic selector and content.

        Returns:
            Task: A configured Task instance.
        """
        host = os.getenv("DEMO_WEBS_ENDPOINT", "http://127.0.0.1")
        port = os.getenv("DEMO_WEBS_STARTING_PORT", "8000")
        full_url = f"{host}:{port}/"

        test = FindInHtmlTest(
            selector=Selector(
                type=SelectorType.ATTRIBUTE_VALUE_SELECTOR,
                value=".alert.alert-info"
            ),
            content="Showing movies in Action genre"
        )

        return Task(
            prompt="Add a new movie with the title 'Inception', set genres to 'Science Fiction, Thriller', and save it.",
            url=full_url,
            tests=[test]
        )

    def test_action_generation_and_evaluation(self):
        """
        Tests whether actions are correctly generated and evaluated.
        """
        # task_solution = self.web_agent.solve_task_sync(task=self.task)
        task_solution = self.loop.run_until_complete(self.web_agent.solve_task_sync(task=self.task))

        # Validate generated actions
        self.assertTrue(task_solution, "No actions were generated.")
        self.assertIsInstance(task_solution.actions, list, "Generated actions should be in a list format.")
        self.assertTrue(all(isinstance(action, BaseAction) for action in task_solution.actions), "All generated actions should be instances of BaseAction.")

        print(f"Generated {len(task_solution.actions)} actions:")
        for idx, action in enumerate(task_solution.actions, start=1):
            print(f"{idx}: {action}")

        # Evaluate the actions
        web_project = self.loop.run_until_complete(initialize_demo_webs_projects(demo_web_projects))
        web_project[0].relevant_data = ({"authorization": {"email": "employee@employee.com", "password": "employee"}},)

        task_solution = TaskSolution(actions=task_solution.actions, web_agent_id=self.web_agent_id)
        evaluator = ConcurrentEvaluator(web_project[0], EvaluatorConfig())
        evaluated_task = self.loop.run_until_complete(evaluator.evaluate_single_task_solution(self.task, task_solution))

        self.assertTrue(evaluated_task, "Task evaluation failed.")

        print("\n--- Evaluation Results ---")
        print(f"Final score: {evaluated_task.feedback.final_score}")

    def tearDown(self):
        self.loop.close()
        self.web_agent = None
        self.app_bootstrap = None


if __name__ == "__main__":
    unittest.main()

