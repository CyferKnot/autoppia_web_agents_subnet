import re
from typing import Any


def normalize_test_config(test_config: dict[str, Any]) -> dict[str, Any]:
    """
    Converts LLM-produced test_config (with nested 'fields') into a flattened structure.
    """
    raw_test_type = test_config.get("test_type")

    if "fields" in test_config and isinstance(test_config["fields"], dict):
        fields = test_config.pop("fields")
        test_config.update(fields)

    test_type_mapping = {
        "FindInHtmlTest": "frontend",
        "CheckEventTest": "backend",
        "JudgeBaseOnHTML": "frontend",
        "OpinionBaseOnScreenshot": "frontend",
        "CheckUrlTest": "frontend",
    }

    if raw_test_type in test_type_mapping:
        test_config["test_type"] = test_type_mapping[raw_test_type]
        if raw_test_type in ["JudgeBaseOnHTML", "OpinionBaseOnScreenshot"]:
            test_config["name"] = raw_test_type


def extract_domain(url: str) -> str:
    """Extract domain from a full URL."""
    if not url:
        return ""
    pattern = re.compile(r"https?://([^/]+)")
    match = pattern.match(url)
    return match.group(1).lower() if match else ""


def clean_examples(examples):
    """
    Elimina el campo 'prompt_for_task_generation' de cada ejemplo en la lista
    """
    cleaned_examples = []
    for example in examples:
        cleaned_example = example.copy()
        if "prompt_for_task_generation" in cleaned_example:
            del cleaned_example["prompt_for_task_generation"]
        cleaned_examples.append(cleaned_example)
    return cleaned_examples


def enum_to_raw_recursive(obj: Any) -> Any:
    """
    Recursively replace Enum instances with their `.value`.
    """
    import enum

    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: enum_to_raw_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [enum_to_raw_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(enum_to_raw_recursive(v) for v in obj)
    return obj

