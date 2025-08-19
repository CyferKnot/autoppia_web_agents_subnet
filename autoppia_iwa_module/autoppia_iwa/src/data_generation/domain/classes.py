# file: data_generation/domain/classes.py

import uuid
from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field, PrivateAttr

# Import your test classes:
from autoppia_iwa.src.data_generation.domain.tests_classes import (
    CheckEventTest, CheckUrlTest, FindInHtmlTest,
    JudgeBaseOnHTML, JudgeBaseOnScreenshot
)
from autoppia_iwa.src.demo_webs.classes import UseCase


class BrowserSpecification(BaseModel):
    viewport_width: int = 1920
    viewport_height: int = 1080
    screen_width: int = 1920
    screen_height: int = 1080
    device_pixel_ratio: float = 1.0
    scroll_x: int = 0
    scroll_y: int = 0
    browser_x: int = 0
    browser_y: int = 0


TestUnion = Annotated[
    CheckUrlTest | FindInHtmlTest | CheckEventTest | JudgeBaseOnHTML | JudgeBaseOnScreenshot,
    Field(discriminator="type")
]


class Task(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique identifier for the task")
    scope: Literal["global", "local"] = Field(default="local", description="Task scope: 'global' for system-wide tasks, 'local' for specific context tasks")
    is_web_real: bool = Field(default=False, description="Indicates if the task operates on a real web environment versus simulation")
    web_project_id: str | None = Field(default=None, description="Web project ID")
    url: str = Field(..., description="Target URL where the task will be executed")
    prompt: str = Field(..., description="Natural language description of the task objectives and requirements")
    html: str = Field(default_factory=str, description="Complete HTML content of the target page")
    clean_html: str = Field(default_factory=str, description="Optimized HTML content with reduced overhead for processing")
    interactive_elements: str | None = Field(default=None, description="Mapping of interactive elements found in the HTML content, including buttons, forms, etc.")
    screenshot: str | None = Field(default=None, description="Base64-encoded screenshot of the environment")
    screenshot_description: str | None = Field(default=None, description="Textual description of the screenshot content and relevant elements")
    specifications: BrowserSpecification = Field(default_factory=BrowserSpecification, description="Browser configuration and requirements for task execution")
    tests: list[TestUnion] = Field(default_factory=list, description="Collection of validation tests that verify the task")
    milestones: list["Task"] | None = Field(default=None, description="Ordered list of Subtasks that must be completed sequentially")
    relevant_data: dict[str, Any] = Field(default_factory=dict, description="Additional contextual data required for task execution")
    success_criteria: str | None = Field(default=None, description="Clear definition of conditions that indicate successful task completion")
    use_case: UseCase | None = None
    should_record: bool = False

    _original_prompt: str = PrivateAttr()

    class Config:
        extra = "allow"
        arbitrary_types_allowed = True

    def __init__(self, **data):
        original_prompt = data.get("original_prompt", data.get("prompt", ""))
        super().__init__(**data)
        object.__setattr__(self, "_original_prompt", original_prompt)

    @property
    def original_prompt(self) -> str:
        return self._original_prompt

    @property
    def prompt_with_relevant_data(self) -> str:
        if self.relevant_data:
            return f"{self.prompt}\n Relevant data you may need: {self.relevant_data}"
        return self.prompt

    def model_dump(self, *args, **kwargs) -> dict:
        dump = super().model_dump(*args, **kwargs)
        if "screenshot" in dump:
            dump["screenshot"] = "None"
        return dump

    def nested_model_dump(self, *args, **kwargs) -> dict[str, Any]:
        base_dump = self.model_dump(*args, **kwargs)
        base_dump["tests"] = [test.model_dump() for test in self.tests]
        return base_dump

    def serialize(self) -> dict:
        serialized = self.model_dump()
        serialized["tests"] = [test.model_dump() for test in self.tests]
        if self.milestones:
            serialized["milestones"] = [m.serialize() for m in self.milestones]
        if self.use_case:
            serialized["use_case"] = self.use_case.serialize()
        serialized.pop("html", None)
        serialized.pop("clean_html", None)
        return serialized

    @classmethod
    def deserialize(cls, data: dict) -> "Task":
        if "use_case" in data:
            data["use_case"] = UseCase.deserialize(data["use_case"])
        task = cls(**data)
        object.__setattr__(task, "_original_prompt", data.get("prompt", ""))
        return task

    def clean_task(self) -> dict:
        cleaned = self.model_dump(
            exclude={
                "tests",
                "html",
                "clean_html",
                "milestones",
                "use_case",
                "interactive_elements",
            }
        )
        cleaned["original_prompt"] = self.original_prompt
        return {k: v for k, v in cleaned.items() if v is not None}

    def prepare_for_agent(self, web_agent_id: str) -> "Task":
        import copy
        task_copy = copy.deepcopy(self)

        for key, value in task_copy.relevant_data.items():
            if isinstance(value, str):
                task_copy.relevant_data[key] = value.replace("<web_agent_id>", web_agent_id)
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, str):
                        value[sub_key] = sub_value.replace("<web_agent_id>", web_agent_id)
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, str):
                        value[i] = item.replace("<web_agent_id>", web_agent_id)

        if isinstance(task_copy.prompt, str):
            task_copy.prompt = task_copy.prompt.replace("<web_agent_id>", web_agent_id)

        return task_copy


class TaskGenerationConfig(BaseModel):
    save_task_in_db: bool = False
    num_of_urls: int = 5
    random_urls: bool = True
    generate_local_tasks: bool = False
    generate_global_tasks: bool = True
    prompts_per_url: int = 20
    prompts_per_use_case: int = 1
    num_use_cases: int = 3
    final_task_limit: int = 50

