from enum import Enum
from typing import Any, ClassVar, Optional

from loguru import logger
from playwright.async_api import Page
from pydantic import BaseModel, ConfigDict, Field


class SelectorType(str, Enum):
    ATTRIBUTE_VALUE_SELECTOR = "attributeValueSelector"
    TAG_CONTAINS_SELECTOR = "tagContainsSelector"
    XPATH_SELECTOR = "xpathSelector"


class Selector(BaseModel):
    type: SelectorType
    attribute: str | None = None
    value: str
    case_sensitive: bool = False

    model_config = ConfigDict(use_enum_values=True)

    def to_playwright_selector(self) -> str:
        ATTRIBUTE_FORMATS = {
            "id": "#{value}",
            "class": ".{value}",
            "placeholder": "[placeholder='{value}']",
            "name": "[name='{value}']",
            "role": "[role='{value}']",
            "value": "[value='{value}']",
            "type": "[type='{value}']",
            "aria-label": "[aria-label='{value}']",
            "aria-labelledby": "[aria-labelledby='{value}']",
            "data-testid": "[data-testid='{value}']",
            "data-custom": "[data-custom='{value}']",
            "href": "a[href='{value}']",
        }

        selector_type = SelectorType(self.type)

        if selector_type == SelectorType.ATTRIBUTE_VALUE_SELECTOR:
            if not self.attribute:
                raise ValueError("Attribute must be specified for ATTRIBUTE_VALUE_SELECTOR")

            if self.attribute == "id":
                clean_value = self.value.lstrip("#")
                return f"#{clean_value}"
            elif self.attribute == "class":
                classes = self.value.strip().split()
                clean_classes = [cls.lstrip(".") for cls in classes]
                return "".join(f".{cls}" for cls in clean_classes)
            elif self.attribute in ATTRIBUTE_FORMATS:
                return ATTRIBUTE_FORMATS[self.attribute].format(value=self.value)
            else:
                return f"[{self.attribute}='{self.value}']"

        elif selector_type == SelectorType.TAG_CONTAINS_SELECTOR:
            options = "" if self.case_sensitive else "i"
            quoted_value = repr(self.value)
            return f"text={quoted_value}{' ' + options if options else ''}"

        elif selector_type == SelectorType.XPATH_SELECTOR:
            if self.value.strip().startswith("//") or self.value.strip().startswith("(//"):
                return f"xpath={self.value}"
            else:
                return f"xpath=//{self.value}"

        else:
            raise ValueError(f"Unsupported selector type: {self.type}")


class ActionRegistry:
    _registry: ClassVar[dict[str, type["BaseAction"]]] = {}

    @classmethod
    def register(cls, action_type: str, action_class: type["BaseAction"]):
        action_key = action_type.replace("Action", "").lower()
        cls._registry[action_key] = action_class

    @classmethod
    def get(cls, action_type: str) -> type["BaseAction"]:
        action_key = action_type.replace("Action", "").lower()
        if action_key not in cls._registry:
            raise ValueError(f"Unsupported action type: {action_key}")
        return cls._registry[action_key]


class BaseAction(BaseModel):
    type: str = Field(..., description="Discriminated action type")
    selector: Selector | None = Field(None, description="Optional selector")

    model_config = ConfigDict(extra="allow", use_enum_values=True)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "type") and cls.type:
            ActionRegistry.register(cls.type, cls)

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        raise NotImplementedError("Execute method must be implemented by subclasses.")

    def get_playwright_selector(self) -> str:
        if not self.selector:
            raise ValueError(f"Selector is required for {self.type} action but is missing.")
        try:
            return self.selector.to_playwright_selector()
        except ValueError as e:
            logger.error(f"Invalid selector configuration: {self.selector}. Error: {e}")
            raise ValueError(f"Invalid selector configuration. Error: {e}") from e

    def model_dump(self, **kwargs) -> dict[str, Any]:
        dump = super().model_dump(**kwargs)
        if "selector" in dump and isinstance(self.selector, Selector):
            dump["selector"] = self.selector.model_dump(**kwargs)
        return dump

    @classmethod
    def create_action(cls, action_data: dict) -> Optional["BaseAction"]:
        if not isinstance(action_data, dict):
            logger.error(f"Invalid action_data: {action_data}. Expected a dictionary.")
            raise ValueError("action_data must be a dictionary.")

        new_action_data = {}

        if "selector" in action_data:
            new_action_data["selector"] = action_data["selector"]
        if "action" in action_data:
            new_action_data.update({**action_data["action"]})
        else:
            new_action_data = action_data

        action_type = new_action_data.get("type", "")
        if not action_type:
            logger.error("Missing 'type' in action data.")
            raise ValueError("Action data is missing 'type' field.")
        if action_type == "type":
            new_action_data["text"] = new_action_data.get("value", "")
        if not action_type.endswith("Action"):
            new_action_data["type"] = f"{action_type.capitalize()}Action"

        try:
            action_class = ActionRegistry.get(action_type)
            return action_class(**new_action_data)
        except ValueError as ve:
            logger.error(f"Failed to create action of type '{action_type}': {ve!s}")
        except Exception as e:
            logger.error(f"Error creating action of type '{action_type}': {e!s}")


class BaseActionWithSelector(BaseAction):
    selector: Selector = Field(..., description="The selector used to locate the target element for the action. This is mandatory.")

    async def execute(self, page: Page | None, backend_service: Any, web_agent_id: str):
        raise NotImplementedError("Execute method must be implemented by subclasses of BaseActionWithSelector.")

