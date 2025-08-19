from __future__ import annotations
import json
import re
import time
from typing import Any, Literal

from dependency_injector.wiring import Provide
from loguru import logger

from autoppia_iwa.src.data_generation.domain.classes import Task
from autoppia_iwa.src.data_generation.domain.tests_classes import CheckEventTest
from autoppia_iwa.src.demo_webs.classes import WebProject, UseCase
from autoppia_iwa.src.di_container import DIContainer
from autoppia_iwa.src.llms.domain.interfaces import ILLM
from autoppia_iwa.src.data_generation.application.tasks.globals.tests.utils import enum_to_raw_recursive
from .prompts import CHECK_EVENT_TEST_GENERATION_PROMPT
from .utils import clean_examples


class GlobalTestGenerationPipeline:
    def __init__(
        self,
        web_project: WebProject,
        llm_service: ILLM = Provide[DIContainer.llm_service],
        mode: Literal["llm", "static"] = "llm",
        max_retries: int = 3,
        retry_delay: float = 1.0,
        truncate_html_chars: int = 1500,
    ):
        self.web_project = web_project
        self.llm_service = llm_service
        self.mode = mode
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.truncate_html_chars = truncate_html_chars

    async def add_tests_to_tasks(self, tasks: list[Task]) -> list[Task]:
        for task in tasks:
            if not task.use_case:
                logger.debug(f"Task {task.id} has no UseCase. Skipping test generation.")
                continue

            try:
                if self.mode == "llm":
                    test_definitions = await self._generate_check_event_tests(task)
                    if test_definitions:
                        self._instantiate_tests(task, test_definitions)
                elif self.mode == "static":
                    self._generate_static_check_event_test(task)
                else:
                    logger.error(f"Unknown test generation mode: {self.mode}")
            except Exception as e:
                logger.error(f"Failed to generate tests for Task={task.id}: {e!s}")
                logger.debug(f"Exception details: {type(e).__name__}, {e!r}")
                raise

        return tasks

    async def _generate_check_event_tests(self, task: Task) -> list[dict[str, Any]]:
        use_case: UseCase = task.use_case
        truncated_html = task.clean_html[:self.truncate_html_chars] if task.clean_html else ""
        screenshot_desc = task.screenshot_description or ""
        interactive_elements = task.interactive_elements or "[]"
        cleaned_examples = clean_examples(use_case.examples)
        examples = json.dumps(cleaned_examples, indent=2)

        llm_prompt = CHECK_EVENT_TEST_GENERATION_PROMPT.format(
            use_case_name=use_case.name,
            use_case_description=use_case.description,
            task_prompt=task.prompt,
            examples=examples,
            event_source_code=use_case.event_source_code,
            truncated_html=truncated_html,
            screenshot_desc=screenshot_desc,
            interactive_elements=str(interactive_elements),
        )

        for attempt in range(self.max_retries):
            try:
                response = await self.llm_service.async_predict(
                    messages=[{"role": "system", "content": llm_prompt}],
                    json_format=True,
                )
                logger.debug(f"[RAW LLM RESPONSE for Task {task.id}]\n{response}")
                test_dicts = self._parse_llm_response(response)
                if test_dicts:
                    logger.info(f"Generated {len(test_dicts)} CheckEventTest(s) for task {task.id} on attempt {attempt + 1}.")
                    return test_dicts

                logger.warning(f"Attempt {attempt + 1}: Empty or invalid test list for Task {task.id}. Retrying...")
                time.sleep(self.retry_delay)
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for Task {task.id}: {e!s}. Retrying...")
                time.sleep(self.retry_delay)

        logger.error(f"All {self.max_retries} attempts to generate tests for Task {task.id} have failed.")
        return []

    def _generate_static_check_event_test(self, task: Task) -> None:
        constraints: list[dict[str, Any]] = task.use_case.constraints or []
        criteria: dict[str, Any] = {}

        for raw in constraints:
            clean = enum_to_raw_recursive(raw)
            field = clean.get("field")
            operator = clean.get("operator", "equals")
            value = clean.get("value")

            if field is None:
                logger.warning(f"Constraint without 'field' skipped: {clean}")
                continue

            criteria[field] = value if operator == "equals" else {"operator": operator, "value": value}

        test_def = {
            "type": "CheckEventTest",
            "event_name": task.use_case.name,
            "event_criteria": criteria,
        }

        try:
            check_event_test = CheckEventTest(**test_def)
            task.tests.append(check_event_test)
            logger.debug(f"Added static CheckEventTest to Task {task.id} with {len(criteria)} criteria")
        except Exception as e:
            logger.error(f"Failed to instantiate static CheckEventTest for Task {task.id}: {e!s}")

    def _instantiate_tests(self, task: Task, test_definitions: list[dict[str, Any]]) -> None:
        for test_def in test_definitions:
            try:
                check_event_test = CheckEventTest(**test_def)
                task.tests.append(check_event_test)
                logger.debug(f"Added LLM CheckEventTest to Task {task.id}: {check_event_test.event_name}")
            except Exception as e:
                logger.error(f"Failed to instantiate CheckEventTest for Task {task.id}: {e!s}")

    def _parse_llm_response(self, response: Any) -> list[dict[str, Any]]:
        if isinstance(response, list):
            return self._validate_test_list(response)

        if isinstance(response, dict):
            if response.get("type") == "CheckEventTest":
                return self._validate_test_list([response])
            for value in response.values():
                if isinstance(value, list):
                    return self._validate_test_list(value)
            return []

        if isinstance(response, str):
            try:
                data = json.loads(response.strip())
                if isinstance(data, list):
                    return self._validate_test_list(data)
                elif isinstance(data, dict):
                    if data.get("type") == "CheckEventTest":
                        return self._validate_test_list([data])
                    for value in data.values():
                        if isinstance(value, list):
                            return self._validate_test_list(value)
            except json.JSONDecodeError:
                match = re.search(r"\[\s*{.*}\s*\]", response, re.DOTALL)
                if match:
                    try:
                        array_str = match.group(0)
                        data = json.loads(array_str)
                        return self._validate_test_list(data)
                    except json.JSONDecodeError:
                        pass
            return []

        logger.warning(f"Unexpected type for LLM response: {type(response)}")
        return []

    def _validate_test_list(self, test_list: list[Any]) -> list[dict[str, Any]]:
        valid_tests = []
        for test_item in test_list:
            if isinstance(test_item, dict) and test_item.get("type") == "CheckEventTest":
                valid_tests.append(test_item)
        return valid_tests

