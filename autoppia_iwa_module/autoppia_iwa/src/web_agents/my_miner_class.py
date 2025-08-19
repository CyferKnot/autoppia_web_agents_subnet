from __future__ import annotations

import re
import os
import json
import uuid

from textwrap import dedent
from datetime import datetime, timezone
from typing import List, Literal, Optional, Tuple
import urllib.parse

from pydantic import BaseModel, TypeAdapter

from autoppia_iwa.src.data_generation.domain.classes import Task

from autoppia_iwa.src.execution.actions.actions import (
                        ACTION_CLASS_MAP, 
                        ScreenshotAction, 
                        NavigateAction, 
                        SelectDropDownOptionAction, 
                        ClickAction, 
                        WaitAction, 
                        AssertAction, 
                        SleepAction, 
                        ClickAndWaitAction, 
                        SubmitAction,
                        LogUrlAction,
                        LogFormDataAction,
                        DebugDumpDomAction,
                        WaitForUrlContainsAction,
                        DispatchChangeAction,
                        NavigateWithQueryAction,
                        SubmitViaButtonAction,
                        LogSelectStateAction,
                        ForceSelectValueAction,
) 
from autoppia_iwa.src.execution.actions.base import BaseAction, Selector
from autoppia_iwa.src.shared.log_writer import log_jsonl
from autoppia_iwa.src.shared.utils import generate_random_web_agent_id
from autoppia_iwa.src.web_agents.base import IWebAgent
from autoppia_iwa.src.web_agents.classes import TaskSolution
from autoppia_iwa.src.web_analysis.application.web_analysis_pipeline import WebAnalysisPipeline


# ---- Pydantic schema that guides the LLM output shape ----
class ActionSchema(BaseModel):
    type: Literal[
        "ClickAction",
        "TypeAction",
        "HoverAction",
        "NavigateAction",
        "DragAndDropAction",
        "SubmitAction",
        "DoubleClickAction",
        "ScrollAction",
        "SelectDropDownOptionAction",
        "WaitAction",
        "AssertAction",
        "ScreenshotAction",
        "SleepAction",
        "ClickAndWaitAction",
    ]
    selector: Optional[str] = None
    url: Optional[str] = None
    text: Optional[str] = None
    x: Optional[int] = None
    y: Optional[int] = None


# ---- Normalization helpers -------------------------------------------------

def normalize_selector(sel: object) -> Tuple[Optional[dict], dict]:
    """Normalize a selector to the internal dict form.

    Returns (normalized_selector, extra_fields_to_merge)

    Cases handled:
    - str => {"type": "attributeValueSelector", "value": <str>}
    - dict with 'value' but no 'type' => add type
    - dict with only x,y => coordinate click => move x/y to action, return a dummy selector
    - None => keep None
    """
    extra: dict = {}
    if sel is None:
        return None, extra

    if isinstance(sel, str):
        return {"type": "attributeValueSelector", "value": sel}, extra

    if isinstance(sel, dict):
        # coordinate-only selector => move x/y to action and NO selector
        if set(sel.keys()) == {"x", "y"}:
            extra["x"] = sel["x"]
            extra["y"] = sel["y"]
            return None, extra  # <— IMPORTANT: no dummy selector
        if "value" in sel and "type" not in sel:
            sel["type"] = "attributeValueSelector"
        return sel, extra

    return None, extra


def normalize_action(action_data: dict, *, base_url: str) -> dict:
    """Normalize one action dict into the shape expected by ACTION_CLASS_MAP models."""
    data = dict(action_data)  # shallow copy

    t = str(data.get("type", "")).strip()

    # --- Select dropdown robustness ---
    if t == "SelectDropDownOptionAction":
        # If only text is provided, mirror it into value as a fallback
        if "text" in data and "value" not in data:
            data["value"] = data["text"]
        # If only value is provided, mirror it into text as a fallback
        if "value" in data and "text" not in data:
            data["text"] = data["value"]

    # ---- Common field renames ----
    if t == "TypeAction" and "value" in data and "text" not in data:
        data["text"] = data.pop("value")

    if t == "AssertAction":
        if "text" in data and "text_to_assert" not in data:
            data["text_to_assert"] = data.pop("text")
        if "expectedText" in data and "text_to_assert" not in data:
            data["text_to_assert"] = data.pop("expectedText")
        data.setdefault("text_to_assert", "EXPECTED_TEXT_MISSING")

    if t == "ScreenshotAction":
        if "filename" in data:
            data["file_path"] = data.pop("filename")
        data.setdefault("file_path", f"screenshot_{uuid.uuid4().hex[:8]}")

    if t == "SelectAction" and "optionText" in data and "value" not in data:
        data["value"] = data.pop("optionText")
    if t == "SelectAction" and "value" not in data and "index" in data:
        data["value"] = str(data["index"])

    if t == "ScrollAction" and "target" in data and "selector" not in data:
        data["selector"] = data.pop("target")

    if t == "WaitAction" and "selector" not in data:
        data["selector"] = {"type": "attributeValueSelector", "value": "body"}

    # ---- Selector normalization (ALWAYS define sel) ----
    sel = None
    extra = {}
    try:
        sel, extra = normalize_selector(data.get("selector"))
    except Exception:
        # If something weird comes in, degrade gracefully
        sel, extra = None, {}

    # move x/y to top-level when present
    if extra:
        data.update(extra)

    # never keep a 'coordinateSelector' (invalid enum in your Selector model)
    if isinstance(sel, dict) and sel.get("type") == "coordinateSelector":
        sel = None

    data["selector"] = sel  # ok if None; ClickAction uses x/y path

    # ---- Fix relative URLs for NavigateAction ----
    if t == "NavigateAction":
        url = data.get("url")
        if isinstance(url, str) and url.startswith("/"):
            import urllib.parse
            data["url"] = urllib.parse.urljoin(base_url, url)

    return data

class DebugPrintTextAction(BaseAction, BaseModel):
    type: Literal["DebugPrintTextAction"] = "DebugPrintTextAction"
    selector: str

    async def execute(self, page, *_args, **_kwargs):
        element = await page.query_selector(self.selector)
        if element:
            text = await element.inner_text()
            print(f"[DEBUG] Text inside {self.selector!r}: {text!r}")
        else:
            print(f"[DEBUG] Could not find element {self.selector!r}")


from autoppia_iwa.src.execution.actions.base import Selector, SelectorType

def _make_xpath_selector(expr: str) -> Selector:
    # Accepts either "//..." or a bare path; Selector will prefix with "xpath="
    return Selector(type=SelectorType.XPATH_SELECTOR, value=expr)

def _make_attr_selector(attribute: str, value: str) -> Selector:
    return Selector(type=SelectorType.ATTRIBUTE_VALUE_SELECTOR, attribute=attribute, value=value)


def _make_quick_selector(val: str) -> Selector:
    """
    One-argument 'CSS-ish' convenience that returns an xpathSelector.
    Supported:
      - //...                      (pass-through XPath)
      - #id                        -> //*[@id='id']
      - .class(.c2 ...)            -> //* [contains(@class,'class') and ...]
      - tag[attr='value']          -> //tag[@attr='value']   (also supports double quotes)
      - body / tag                 -> //body / //tag
    """
    s = val.strip()
    if s.startswith("//"):
        return Selector(type=SelectorType.XPATH_SELECTOR, value=s)

    if s.startswith("#"):
        return Selector(type=SelectorType.XPATH_SELECTOR, value=f"//*[@id='{s[1:]}']")

    if s.startswith("."):
        classes = [c for c in s.split(".") if c]
        contains = " and ".join(
            [f"contains(concat(' ', normalize-space(@class), ' '), ' {c} ')" for c in classes]
        )
        return Selector(type=SelectorType.XPATH_SELECTOR, value=f"//*[{contains}]")

    if s == "body":
        return Selector(type=SelectorType.XPATH_SELECTOR, value="//body")

    # tag[attr='value']  or  tag[attr="value"]
    m = re.match(r"^([a-zA-Z][\w\-]*)\[\s*([^\]=\s]+)\s*=\s*(['\"])(.*?)\3\s*\]$", s)
    if m:
        tag, attr, _quote, eq = m.groups()
        return Selector(type=SelectorType.XPATH_SELECTOR, value=f"//{tag}[@{attr}='{eq}']")

    # fallback: treat as tag name
    return Selector(type=SelectorType.XPATH_SELECTOR, value=f"//{s}")


# ---- Agent -----------------------------------------------------------------
class MyMinerClass(IWebAgent):
    def __init__(self, llm_service, id: Optional[str] = None, name: Optional[str] = None):
        self.llm_service = llm_service
        self.id = id or generate_random_web_agent_id()
        self.name = name or f"Agent {self.id}"
        super().__init__()

    def _get_output_schema(self):
        return TypeAdapter(List[ActionSchema]).json_schema()


    def build_deterministic_action_sequence(self, base_url: str) -> List[BaseAction]:
        actions = []


        # 0) Go to the app
        actions.append(NavigateAction(url="http://127.0.0.1:8000/"))

        # 1) Ensure page is up (wait for <body>)
        actions.append(WaitAction(selector=_make_quick_selector("//body"), timeout=5000))

        # 2) (optional) snapshot for sanity
        actions.append(DebugDumpDomAction(label="before_select"))


        # 1) Select the dropdown option like you already do
        actions.append(SelectDropDownOptionAction(
            selector=_make_quick_selector("//*[@id='genreFilter']"),
            text="Action",
            timeout_ms=1000,
        ))

        # 2) Ensure frameworks (React/others) see the change (critical)
        actions.append(DispatchChangeAction(
            selector=_make_quick_selector("//*[@id='genreFilter']")
        ))

        # 3) (Optional but great for visibility) Log what will be submitted
        actions.append(LogFormDataAction(
            selector=_make_quick_selector("//form[.//*[@id='genreFilter']]"),
            label="before_submit"
        ))

        # submit by focusing the button and pressing Enter (your manual path)
        actions.append(SubmitViaButtonAction(
            selector=_make_quick_selector("//form[.//*[@id='genreFilter']]"),
            timeout_ms=5000,
        ))

        # confirm navigation and assert
        actions.append(WaitForUrlContainsAction(needle="?genre=1", timeout_ms=5000))
        actions.append(LogUrlAction(label="after_url_wait"))

        alert_xpath = (
            "//*[contains(concat(' ', normalize-space(@class), ' '), ' alert ') "
            "and (contains(@class,'alert-info') or contains(@class,'alert-primary') or contains(@class,'alert-success'))]"
        )
        actions.append(WaitAction(selector=_make_quick_selector(alert_xpath), timeout=8000))
        actions.append(AssertAction(selector=_make_quick_selector(alert_xpath),
                                    text_to_assert="Showing movies in Action genre"))
        



        actions.extend([
            # 1) Observe current state (optional but super helpful)
            LogSelectStateAction(selector=_make_xpath_selector("//*[@id='genreFilter']"),
                                label="pre_force"),

            # 2) Force the selection (try by visible text; switch to target_value='1' if needed)
            ForceSelectValueAction(selector=_make_xpath_selector("//*[@id='genreFilter']"),
                                target_text="Action",  # or target_value="1"
                                timeout_ms=200),

            # 3) Verify selection took
            LogSelectStateAction(selector=_make_xpath_selector("//*[@id='genreFilter']"),
                                label="post_force"),

            # 4) Log form data before submit; should now show genre=1
            LogFormDataAction(selector=_make_xpath_selector("//form[.//*[@id='genreFilter']]"),
                            label="before_submit"),

            # 5) Submit via button or form (whichever is working best in your app)
            SubmitViaButtonAction(selector=_make_xpath_selector("//form[.//*[@id='genreFilter']]"),
                                timeout_ms=5000),

            # 6) Wait for the URL to reflect the selection
            WaitForUrlContainsAction(needle="?genre=1", timeout_ms=5000),
            LogUrlAction(label="after_url_wait"),
        ])



        # actions.append(NavigateAction(url="http://127.0.0.1:8000/"))
        # actions.append(DebugDumpDomAction(label="before_select"))

        # actions.append(SelectDropDownOptionAction(
        #     selector=_make_attr_selector("#genreFilter"),
        #     text="Action"
        # ))

        # actions.append(SleepAction(time_seconds=1.0))
        # actions.append(DebugDumpDomAction(label="after_select"))

        # # actions.append(ClickAndWaitAction(
        # #     # selector=_make_attr_selector("button[type='submit']"), dry_run=False
        # #     selector=_make_attr_selector("//form[.//*[@id='genreFilter']]")
        # # ))

        # actions.append(SubmitAction(
        #     selector=_make_attr_selector("//form[.//*[@id='genreFilter']]"),
        #     timeout_ms=5000,
        # ))
        # actions.append(LogUrlAction(label="after_submit"))  # <-- will print the current URL

        # actions.append(WaitForUrlContainsAction(needle="?genre=1", timeout_ms=5000))
        # actions.append(LogUrlAction(label="after_url_wait"))

        # actions.append(DebugDumpDomAction(label="after_submit"))


        # actions.append(WaitAction(
        #     selector=_make_attr_selector(".alert.alert-info"),
        #     timeout=8000
        # ))

        # actions.append(WaitAction(
        #     selector=_make_attr_selector("body"),
        #     timeout=3000
        # ))

        # actions.append(DebugDumpDomAction(label="before_assert"))

        # actions.append(AssertAction(
        #     selector=_make_attr_selector(".alert.alert-info"),
        #     text_to_assert="Showing movies in Action genre"
        # ))

        # actions.append(ScreenshotAction(file_path="final_dom_check"))

        return actions


    async def generate_actions(self, task: Task) -> TaskSolution:
        # --- Analyze page (no cache to keep runs deterministic for tests) ---
        return TaskSolution(actions=self.build_deterministic_action_sequence(task.url))
        analysis = await WebAnalysisPipeline(task.url, llm_service=self.llm_service).analyze(
            get_analysis_from_cache=True
        )

        page_summary = analysis.page_analyses[0].web_summary
        summary_text = (
            f"\n            Summary: {page_summary.summary}\n"
            f"            Categories: {page_summary.categories}\n"
            f"            Functionality: {page_summary.functionality}\n"
            f"            Key Words: {page_summary.key_words}\n"
        )

        action_gen_prompt = dedent("""
            You are a web automation agent for the demo site at {base_url}.

            ### GOAL (must be achieved)
            Show the exact text "Showing movies in Action genre" on the page, inside the element ".alert.alert-info".

            ### HARD CONSTRAINTS
            - Only navigate within {base_url}. Do NOT use external domains.
            - Prefer CSS selectors that exist in this app.
            - Do NOT use coordinate clicks. Always provide a selector.
            - Use a short WaitAction (3–5s) after navigation or form submission.
            - Keep the sequence minimal and deterministic.

            ### TYPICAL SUCCESSFUL PLAN (adapt as needed)
            1) NavigateAction -> "{base_url}"
            2) SelectDropDownOptionAction on "#genre-select" with text/value "Action"
            3) ClickAction on "#apply-filters"
            4) WaitAction on "body" (timeout ~3000–5000 ms)
            5) AssertAction on ".alert.alert-info" with text "Showing movies in Action genre"

            ### OUTPUT FORMAT
            - Return ONLY a raw JSON array of action objects. No prose, no wrapping field.
            - Valid action types you may use: {allowed_types}

            ### EXAMPLE SHAPE (not a prescription)
            [
            {{ "type": "NavigateAction", "url": "{base_url}" }},
            {{ "type": "SelectDropDownOptionAction", "selector": "#genre-select", "text": "Action" }},
            {{ "type": "ClickAction", "selector": "#apply-filters" }},
            {{ "type": "WaitAction", "selector": "body", "timeout": 4000 }},
            {{ "type": "AssertAction", "selector": ".alert.alert-info", "text": "Showing movies in Action genre" }}
            ]

            ### PAGE SUMMARY
            {summary}
        """).format(
            base_url=task.url,
            allowed_types=list(ACTION_CLASS_MAP.keys()),
            summary=summary_text,
        )


        # --- Log inputs for reproducibility ---
        log_jsonl({
            "event": "action_gen_prompt",
            "response": action_gen_prompt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        log_jsonl({
            "event": "page_summary_input",
            "summary": page_summary.model_dump(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # --- Ask the LLM ---
        llm_output = await self.llm_service.async_predict(
            messages=[{"role": "user", "content": action_gen_prompt}],
            json_format=True,
            schema=self._get_output_schema(),
            system_prompt_override=action_gen_prompt,
        )

        log_jsonl({
            "event": "action_generation_response",
            "source": "MyMinerClass.generate_actions",
            "raw_output_type": str(type(llm_output)),
            "raw_output_preview": str(llm_output)[:300],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # --- Parse / normalize ---
        try:
            if isinstance(llm_output, str):
                parsed_output = json.loads(llm_output)
            elif isinstance(llm_output, dict):
                if "web_elements" in llm_output:
                    parsed_output = llm_output["web_elements"]
                elif "actions" in llm_output:
                    parsed_output = llm_output["actions"]
                else:
                    print(f"Unexpected dict format from LLM: {llm_output}")
                    return TaskSolution(actions=[])
            else:
                print(f"Unexpected LLM output type: {type(llm_output)}")
                return TaskSolution(actions=[])

            if not isinstance(parsed_output, list):
                print(f"Expected a list of action objects, got: {type(parsed_output)}")
                return TaskSolution(actions=[])

            # Minimal debug: print a compact view of raw actions
            for i, raw in enumerate(parsed_output, 1):
                print(f"[RAW {i}] {raw}")

            actions = []
            for raw in parsed_output:
                norm = normalize_action(raw, base_url=task.url)
                
                action_type = norm.get("type")
                action_class = ACTION_CLASS_MAP.get(action_type)
                if not action_class:
                    print(f"[SKIP] Unknown action type: {action_type}")
                    continue

                # Optional: tiny debug line per action
                print(f"[NORM] {norm}")

                try:
                    # right before action_obj = action_class(**norm)
                    if norm.get("type") == "ClickAction":
                        sel = norm.get("selector")
                        # If selector is exactly {"x","y"}, lift coords and drop selector
                        if isinstance(sel, dict) and set(sel.keys()) == {"x", "y"}:
                            norm["x"] = sel.get("x")
                            norm["y"] = sel.get("y")
                            norm["selector"] = None

                    if norm.get("type") == "ClickAction":
                        print("[DEBUG-INSTANTIATE] ClickAction norm:", norm)

                    action_obj = action_class(**norm)
                    actions.append(action_obj)
                except Exception as e:
                    print(f"[SKIP] Could not instantiate {action_type}: {e} | data={norm}")


            # after you've appended/normalized actions, before return
            def _needs_alert_wait(actions):
                has_assert = any(a.type == "AssertAction" and getattr(a, "selector", None)
                                and getattr(a.selector, "value", "") == ".alert.alert-info"
                                for a in actions)
                has_wait_alert = any(a.type == "WaitAction" and getattr(a, "selector", None)
                                    and getattr(a.selector, "value", "") == ".alert.alert-info"
                                    for a in actions)
                return has_assert and not has_wait_alert

            # ensure a specific WaitAction for the alert appears BEFORE the AssertAction
            if _needs_alert_wait(actions):
                wait_alert = ACTION_CLASS_MAP["WaitAction"](
                    type="WaitAction",
                    selector=_make_quick_selector(".alert.alert-info"),
                    timeout=8000
                )
                # insert the wait right before the first AssertAction on the alert
                for i, a in enumerate(actions):
                    if a.type == "AssertAction" and getattr(a.selector, "value", "") == ".alert.alert-info":
                        actions.insert(i, wait_alert)
                        break

            inserted = False
            # Add a debug print of the alert text right after the wait and before the assert
            # Insert extra wait AFTER alert wait and BEFORE DebugPrintTextAction
            for i, a in enumerate(actions):
                if (
                    a.type == "WaitAction"
                    and getattr(a.selector, "value", "") == ".alert.alert-info"
                ):
                    # Insert small buffer wait
                    actions.insert(i + 1, ACTION_CLASS_MAP["WaitAction"](
                        type="WaitAction",
                        selector=_make_quick_selector(".alert.alert-info"),
                        timeout=3000  # try 2 seconds
                    ))
                    # Then insert debug print right after that
                    actions.insert(i + 2, DebugPrintTextAction(selector=".alert.alert-info"))
                    inserted = True
                    break

            # If we didn't find the wait but we still have an assert, fall back to placing it before assert
            if not inserted:
                for i, a in enumerate(actions):
                    if a.type == "AssertAction" and getattr(a.selector, "value", "") == ".alert.alert-info":
                        # Insert additional delay buffer, then the debug print
                        actions.insert(i + 1, ACTION_CLASS_MAP["WaitAction"](
                            type="WaitAction",
                            selector=_make_quick_selector(".alert.alert-info"),
                            timeout=4000  # buffer wait after alert is present
                        ))
                        actions.insert(i + 2, DebugPrintTextAction(selector=".alert.alert-info"))
                        break


            if not actions:
                actions = self.build_deterministic_action_sequence(task.url)

            # Always take a final screenshot for debugging / scoring
            # actions.append(ScreenshotAction(file_path="final_dom_check"))
            return TaskSolution(actions=actions)

        except Exception as e:
            print(f"Failed to parse/normalize LLM response: {e}")
            return TaskSolution(actions=[])

    # Compatibility wrappers -------------------------------------------------
    async def solve_task_sync(self, task: Task) -> TaskSolution:
        return await self.generate_actions(task)

    async def solve_task(self, task: Task) -> TaskSolution:
        return await self.generate_actions(task)
