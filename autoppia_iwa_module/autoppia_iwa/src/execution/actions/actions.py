# actions.py
from pydantic import model_validator

import os
import asyncio
from datetime import datetime, timezone
import json
from functools import wraps
from typing import Annotated, Literal, Optional

from loguru import logger
from playwright.async_api import Page
from pydantic import Field

# Use your new combined base classes
from autoppia_iwa.src.execution.actions.base import BaseAction, BaseActionWithSelector, Selector

action_logger = logger.bind(action="autoppia_action")
logger.disable("autoppia_action")  # Disable logging for agent actions execution as its so annoying


def log_action(action_name: str):
    """Decorator to log action execution around the `execute` call."""

    def decorator(func):
        @wraps(func)
        async def wrapper(self, page: Page | None, backend_service, web_agent_id: str):
            action_logger.debug(f"Executing {action_name} with data: {self.model_dump()}")
            try:
                return await func(self, page, backend_service, web_agent_id)
            except Exception as e:
                # error_details = traceback.format_exc()
                # action_logger.error(f"{action_name} failed: {e}\n\n Traceback: {error_details}")
                # action_logger.error(f"{action_name} failed: {e}")
                raise e

        return wrapper

    return decorator


# -------------------------------------------------------------------
# Concrete Actions
# -------------------------------------------------------------------


class ClickAction(BaseActionWithSelector):
    type: Literal["ClickAction"] = "ClickAction"
    selector: Optional[Selector] = None
    x: int | None = None
    y: int | None = None

    @model_validator(mode="before")
    def _coerce_selector_or_coords(cls, values):
        sel = values.get("selector")
        # If selector came as {"x":..., "y":...}, lift to top-level and leave selector=None
        if isinstance(sel, dict) and set(sel.keys()) == {"x", "y"}:
            values["x"] = sel.get("x")
            values["y"] = sel.get("y")
            values["selector"] = None
        # Do NOT fabricate any selector when x/y are present
        return values


class DoubleClickAction(BaseActionWithSelector):
    type: Literal["DoubleClickAction"] = "DoubleClickAction"
    selector: Optional[Selector] = None

    @log_action("DoubleClickAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        selector_str = self.get_playwright_selector()

        if self.selector:
            selector_str = self.get_playwright_selector()
            await page.dblclick(selector_str)
        elif self.x is not None and self.y is not None:
            await page.mouse.dblclick(self.x, self.y)
        else:
            raise ValueError("Either a selector or (x, y) must be provided.")


class NavigateAction(BaseAction):
    type: Literal["NavigateAction"] = "NavigateAction"
    url: str | None = ""
    go_back: bool = False
    go_forward: bool = False

    @log_action("NavigateAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        if self.go_back:
            await page.go_back()
        elif self.go_forward:
            await page.go_forward()
        elif not self.url:
            raise ValueError("URL must be provided for navigation.")
        else:
            await page.goto(self.url)


class TypeAction(BaseActionWithSelector):
    type: Literal["TypeAction"] = "TypeAction"
    text: str

    @log_action("TypeAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel_str = self.get_playwright_selector()
        await page.fill(sel_str, self.text)


class SelectAction(BaseActionWithSelector):
    type: Literal["SelectAction"] = "SelectAction"
    value: str

    @log_action("SelectAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel_str = self.get_playwright_selector()
        await page.select_option(sel_str, self.value)


class HoverAction(BaseActionWithSelector):
    type: Literal["HoverAction"] = "HoverAction"

    @log_action("HoverAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel_str = self.get_playwright_selector()
        await page.hover(sel_str)


class WaitAction(BaseActionWithSelector):
    type: Literal["WaitAction"] = "WaitAction"
    timeout: Optional[int] = None     # ms
    time_seconds: Optional[float] = None

    @log_action("WaitAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        # prefer an element wait when a selector was provided (and not "body")
        sel = None
        if self.selector is not None:
            sel = self.get_playwright_selector()

        # If explicit selector and not the generic body, wait for it to appear
        if sel and sel != "body":
            # attached or visible—choose attached first to be lenient; switch to visible if you want strict
            await page.wait_for_selector(sel, state="attached", timeout=self.timeout or 5000)
            return

        # Otherwise fall back to time-based wait
        if self.time_seconds is not None:
            await page.wait_for_timeout(int(self.time_seconds * 1000))
        elif self.timeout is not None:
            await page.wait_for_timeout(self.timeout)
        else:
            await page.wait_for_timeout(1000)


class ScrollAction(BaseAction):
    type: Literal["ScrollAction"] = "ScrollAction"
    value: str | int | None = None
    up: bool = False
    down: bool = False

    async def _scroll_by_value(self, page: Page, value: int) -> None:
        """Scroll the page by a fixed amount."""
        try:
            if self.up:
                await page.evaluate(f"window.scrollBy(0, -{value});")
            elif self.down:
                await page.evaluate(f"window.scrollBy(0, {value});")
        except Exception as e:
            print(f"Failed to scroll by value {value}: {e}\n\n\n Retrying with fallback.")
            fallback_value = "window.innerHeight"
            if self.up:
                await page.evaluate(f"window.scrollBy(0, -{fallback_value});")
            elif self.down:
                await page.evaluate(f"window.scrollBy(0, {fallback_value});")

    @staticmethod
    async def _scroll_to_text(page: Page, text: str) -> None:
        """Scroll the page to a specific text element."""
        locators = [
            page.get_by_text(text, exact=False),
            page.locator(f"text={text}"),
            page.locator(f"//*[contains(text(), '{text}')]"),
        ]
        for locator in locators:
            try:
                if await locator.count() > 0 and await locator.first.is_visible():
                    await locator.first.scroll_into_view_if_needed()
                    await asyncio.sleep(0.5)  # Allow time for the scroll to complete
                    return
            except Exception as e:
                print(f"Failed to scroll to text '{text}' with locator: {e}")
                continue
        raise ValueError(f"Could not scroll to text: {text}")

    @log_action("ScrollAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str) -> None:
        """Execute the scroll action."""
        try:
            if self.value is None:
                scroll_amount = "window.innerHeight"
                if self.up:
                    await page.evaluate(f"window.scrollBy(0, -{scroll_amount});")
                elif self.down:
                    await page.evaluate(f"window.scrollBy(0, {scroll_amount});")
            elif isinstance(self.value, int):
                await self._scroll_by_value(page, self.value)
            elif isinstance(self.value, str):
                if self.value.lower() in ["max", "bottom"]:
                    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                else:
                    await self._scroll_to_text(page, self.value)
        except (Exception, ValueError) as e:
            print(f"ScrollAction failed: {e}. Falling back to keyboard scroll.")
            try:
                await page.keyboard.press("PageDown" if self.down else "PageUp")
            except Exception as kb_error:
                print(f"Keyboard scroll also failed: {kb_error}")
                raise ValueError(f"ScrollAction completely failed: {e}") from kb_error


class SubmitAction(BaseActionWithSelector):
    type: Literal["SubmitAction"] = "SubmitAction"
    timeout_ms: int = 5000  # optional settle wait

    @log_action("SubmitAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("SubmitAction requires a Playwright page")

        sel_str = self.get_playwright_selector()
        locator = page.locator(sel_str)
        if await locator.count() == 0:
            print(f"[SubmitAction] NO ELEMENT for {sel_str!r}", flush=True)
            return

        # Try to submit the form directly
        try:
            submitted = await locator.first.evaluate("""
                (node) => {
                  // If we were given a form, submit it.
                  let form = node;
                  if (!(form instanceof HTMLFormElement)) {
                    form = node.closest('form');
                  }
                  if (!form) return false;

                  // Prefer requestSubmit to trigger submit buttons/validation
                  if (typeof form.requestSubmit === 'function') {
                    form.requestSubmit();
                    return true;
                  }
                  form.submit();
                  return true;
                }
            """)
            if submitted:
                print("[SubmitAction] submitted via requestSubmit/submit()", flush=True)
            else:
                # Fallback: click any submit-like control inside the same form
                submit_locator = locator.first.locator(
                    "input[type='submit'], button[type='submit'], button:has-text('Submit')"
                )
                if await submit_locator.count() > 0:
                    await submit_locator.first.click()
                    print("[SubmitAction] fallback click on submit control", flush=True)
                else:
                    # last resort: keypress Enter on a text-like input inside the form
                    input_locator = locator.first.locator("input, select, textarea")
                    if await input_locator.count() > 0:
                        await input_locator.first.press("Enter")
                        print("[SubmitAction] fallback Enter on first control", flush=True)
                    else:
                        print("[SubmitAction] no controls to press Enter on", flush=True)
        except Exception as e:
            print(f"[SubmitAction] error: {e!r}", flush=True)

        # Optional settle
        try:
            await page.wait_for_load_state("networkidle", timeout=self.timeout_ms)
            print("[SubmitAction] networkidle reached", flush=True)
        except Exception as e:
            print(f"[SubmitAction] networkidle skipped/timeout: {e!r}", flush=True)



class AssertAction(BaseAction):
    type: Literal["AssertAction"] = "AssertAction"
    text_to_assert: str

    @log_action("AssertAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        content = await page.content()
        if self.text_to_assert not in content:
            raise AssertionError(f"'{self.text_to_assert}' not found in page source.")


class DragAndDropAction(BaseAction):
    type: Literal["DragAndDropAction"] = "DragAndDropAction"
    source_selector: str = Field(..., alias="sourceSelector")
    target_selector: str = Field(..., alias="targetSelector")

    @log_action("DragAndDropAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        await page.drag_and_drop(self.source_selector, self.target_selector)


class ScreenshotAction(BaseAction):
    type: Literal["ScreenshotAction"] = "ScreenshotAction"
    file_path: str

    @log_action("ScreenshotAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        await page.screenshot(path=self.file_path)


class SendKeysIWAAction(BaseAction):
    type: Literal["SendKeysIWAAction"] = "SendKeysIWAAction"
    keys: str

    @log_action("SendKeysIWAAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        await page.keyboard.press(self.keys)


class GetDropDownOptionsAction(BaseActionWithSelector):
    type: Literal["GetDropDownOptionsAction"] = "GetDropDownOptionsAction"

    @log_action("GetDropDownOptionsAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        xpath = self.get_playwright_selector()
        all_options = []
        found_dropdown = False

        for i, frame in enumerate(page.frames):
            try:
                options = await frame.evaluate(
                    """
                    (xpath) => {
                        try {
                            const select = document.evaluate(xpath, document, null,
                                XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue;
                            if (!select) return null;
                            return {
                                options: Array.from(select.options).map(opt => ({
                                    text: opt.text.trim(),
                                    value: opt.value,
                                    index: opt.index
                                })),
                                id: select.id || null,
                                name: select.name || null
                            };
                        } catch (e) {
                            return { error: e.toString() };
                        }
                    }
                    """,
                    xpath,
                )

                if options and "error" not in options:
                    found_dropdown = True
                    action_logger.debug(f"Dropdown found in frame {i} (ID: {options.get('id')}, Name: {options.get('name')})")

                    formatted_options = [f"{opt['index']}: text={json.dumps(opt['text'])}" for opt in options["options"]]
                    all_options.extend(formatted_options)

                    # Stop searching after finding the first dropdown with options
                    break
                elif "error" in options:
                    action_logger.debug(f"Frame {i} evaluation error: {options['error']}")

            except Exception as e:
                action_logger.debug(f"Frame {i} evaluate error: {e!s}")

        if found_dropdown:
            msg = "\n".join(all_options) + "\nUse the exact string in SelectDropDownOptionAction"
            action_logger.info(msg)
        else:
            action_logger.warning("No dropdown options found in any frame.")


class SelectDropDownOptionAction(BaseActionWithSelector):
    type: Literal["SelectDropDownOptionAction"] = "SelectDropDownOptionAction"
    text: str
    timeout_ms: int = 1000

    @log_action("SelectDropDownOptionAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        selector_str = self.get_playwright_selector()
        last_error = None

        async def _dispatch_events_on(handle):
            try:
                await handle.evaluate(
                    """(el) => {
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                        el.dispatchEvent(new Event('change', { bubbles: true }));
                    }"""
                )
            except Exception as _:
                # Non-fatal; some pages won’t need this
                pass

        async def try_select(frame, frame_label):
            nonlocal last_error
            try:
                # Wait for element with more tolerance
                select_el = await frame.wait_for_selector(
                    selector_str,
                    state="attached",
                    timeout=self.timeout_ms,
                    strict=True,
                )

                # Verify element type
                tag_name = await select_el.evaluate("el => el.tagName.toLowerCase()")
                if tag_name != "select":
                    action_logger.debug(f"Element at {selector_str} is {tag_name}, not SELECT (frame {frame_label})")
                    return False

                # Strategy 1: label (visible text)
                try:
                    await select_el.select_option(label=self.text, timeout=self.timeout_ms)
                    await _dispatch_events_on(select_el)
                    return True
                except Exception as e:
                    action_logger.debug(f"select_option(label={self.text!r}) failed: {e!s}")
                    last_error = str(e)

                # Strategy 2: value
                try:
                    await select_el.select_option(value=self.text, timeout=self.timeout_ms)
                    await _dispatch_events_on(select_el)
                    return True
                except Exception as e:
                    action_logger.debug(f"select_option(value={self.text!r}) failed: {e!s}")
                    last_error = str(e)

                # Strategy 3: index (derived)
                try:
                    idx = await self._find_option_index(select_el, self.text)
                    if idx is not None and isinstance(idx, int) and idx >= 0:
                        await select_el.select_option(index=idx, timeout=self.timeout_ms)
                        await _dispatch_events_on(select_el)
                        return True
                except Exception as e:
                    action_logger.debug(f"select_option(index=derived) failed: {e!s}")
                    last_error = str(e)

                # Strategy 4: JS fallback (case-insensitive match on label/text or value)
                try:
                    ok = await select_el.evaluate(
                        """(el, needle) => {
                            const n = (needle ?? '').toLowerCase().trim();
                            if (!n) return false;
                            const opts = Array.from(el.options || []);
                            let match = opts.find(o =>
                                (o.label && o.label.toLowerCase().trim() === n) ||
                                (o.text  && o.text.toLowerCase().trim()  === n) ||
                                (o.value && o.value.toLowerCase().trim() === n)
                            );
                            if (!match) {
                                match = opts.find(o =>
                                    (o.label && o.label.toLowerCase().includes(n)) ||
                                    (o.text  && o.text.toLowerCase().includes(n)) ||
                                    (o.value && o.value.toLowerCase().includes(n))
                                );
                            }
                            if (!match) return false;
                            el.value = match.value;
                            el.dispatchEvent(new Event('input',  { bubbles: true }));
                            el.dispatchEvent(new Event('change', { bubbles: true }));
                            return true;
                        }""",
                        self.text,
                    )
                    if ok:
                        return True
                except Exception as e:
                    action_logger.debug(f"JS fallback selection failed: {e!s}")
                    last_error = str(e)

                return False

            except Exception as e:
                last_error = str(e)
                return False

        # Try main frame first
        if await try_select(page.main_frame, "main"):
            return True

        # Try other frames if needed
        for i, frame in enumerate(page.frames):
            if frame == page.main_frame:
                continue
            if await try_select(frame, i):
                return True

        # Fallback: Click the dropdown, then click the option node directly
        try:
            el = await page.wait_for_selector(selector_str, timeout=self.timeout_ms, strict=True)
            await el.click()
            await page.wait_for_timeout(250)
            # Try to find option by exact visible text (normalize whitespace)
            option = await page.wait_for_selector(
                f"xpath=//option[normalize-space(text())={json.dumps(self.text.strip())}]",
                timeout=self.timeout_ms,
            )
            await option.click()
            # Dispatch events on the <select> we clicked
            await _dispatch_events_on(el)
            return True
        except Exception as e:
            last_error = str(e)

        action_logger.error(f"Failed to select option {self.text!r} @ {selector_str}. Last error: {last_error}")
        return False


class UndefinedAction(BaseAction):
    type: Literal["UndefinedAction"] = "UndefinedAction"

    @log_action("UndefinedAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        pass


class IdleAction(BaseAction):
    type: Literal["IdleAction"] = "IdleAction"

    @log_action("IdleAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        pass

class SleepAction(BaseAction):
    type: Literal["SleepAction"] = "SleepAction"
    time_seconds: float

    @log_action("SleepAction")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        await asyncio.sleep(self.time_seconds)


class ClickAndWaitAction(ClickAction):
    type: Literal["ClickAndWaitAction"] = "ClickAndWaitAction"
    dry_run: bool = False  # verify-only mode

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        import inspect
        print("[CWA] start", flush=True)
        if page is None:
            print("[CWA] ERROR: page is None", flush=True)
            return
        try:
            print(f"[CWA] from: {inspect.getsourcefile(self.__class__)}", flush=True)
        except Exception:
            pass

        # --- Resolve selector without get_playwright_selector() ---
        try:
            s = getattr(self, "selector", None)
            if s is None:
                print("[CWA] ERROR: selector is None", flush=True)
                return
            stype = getattr(s, "type", None)
            sval  = getattr(s, "value", None)
            print(f"[CWA] selector object -> type={stype!r} value={sval!r}", flush=True)

            if stype == "xpathSelector":
                sel = sval
            elif stype == "attributeValueSelector":
                # Best-effort conversion (shouldn't hit now that you build xpath upstream)
                attr = getattr(s, "attribute", None)
                if attr:
                    sel = f"//*[@{attr}='{sval}']"
                else:
                    # fall back; may be wrong if sval isn't xpath
                    sel = sval
                print("[CWA] NOTE: attributeValueSelector path used; consider emitting xpathSelector upstream", flush=True)
            elif stype == "tagContainsSelector":
                # Simplistic mapping; adapt if your project expects something else
                sel = f"//{sval}"
                print("[CWA] NOTE: tagContainsSelector mapped to simple //tag xpath", flush=True)
            else:
                print(f"[CWA] ERROR: unsupported selector type: {stype!r}", flush=True)
                return
            print(f"[CWA] resolved sel -> {sel!r}", flush=True)
        except Exception as e:
            print(f"[CWA] ERROR while resolving selector: {e!r}", flush=True)
            return

        # --- Verify presence via locator and query_selector ---
        try:
            locator = page.locator(sel)
            count = await locator.count()
            print(f"[CWA] locator.count = {count}", flush=True)
        except Exception as e:
            print(f"[CWA] ERROR creating/using locator: {e!r}", flush=True)
            return

        try:
            el = await page.query_selector(sel)
            print(f"[CWA] query_selector -> {'FOUND' if el else 'NONE'}", flush=True)
        except Exception as e:
            print(f"[CWA] ERROR in query_selector: {e!r}", flush=True)
            el = None

        if not el and count == 0:
            print(f"[CWA] ABORT: no element resolved for {sel!r}", flush=True)
            return

        # --- Introspect the element (safe) ---
        try:
            target = locator.first
            info = await target.evaluate("""
                (n) => ({
                  tag: n.tagName.toLowerCase(),
                  type: n.getAttribute('type'),
                  disabled: !!n.disabled,
                  name: n.getAttribute('name'),
                  id: n.id || null,
                  hasForm: !!(n.form || n.closest('form')),
                  classes: n.className || ''
                })
            """)
            outer = await target.evaluate("n => n.outerHTML?.slice(0, 200) || ''")
            print(f"[CWA] element info: {info}", flush=True)
            print(f"[CWA] outerHTML[0:200]: {outer!r}", flush=True)
        except Exception as e:
            print(f"[CWA] WARN: introspection failed: {e!r}", flush=True)

        if self.dry_run:
            print("[CWA] dry_run=True; returning without submit/click.", flush=True)
            return

        # --- Submit robustly (requestSubmit -> submit -> click) ---
        submitted = False
        try:
            if isinstance(info, dict) and info.get("tag") == "form":
                # We matched the form itself -> call requestSubmit() with no arg
                await target.evaluate("""
                    (form) => {
                    if (typeof form.requestSubmit === 'function') form.requestSubmit();
                    else form.submit();
                    }
                """)
                print("[CWA] submitted via form.requestSubmit()", flush=True)
            else:
                # We matched a control -> submit its owning form with THIS control as submitter
                await target.evaluate("""
                    (el) => {
                    const form = el.form || el.closest('form');
                    if (form && typeof form.requestSubmit === 'function') form.requestSubmit(el);
                    else if (form) form.submit();
                    else el.click();
                    }
                """)
                print("[CWA] submitted via submitter.requestSubmit()", flush=True)
            submitted = True
        except Exception as e:
            print(f"[CWA] WARN: submit path failed: {e!r}; falling back to click()", flush=True)
            try:
                await target.click()
                submitted = True
                print("[CWA] fallback .click() succeeded", flush=True)
            except Exception as e2:
                print(f"[CWA] ERROR: fallback .click() failed: {e2!r}", flush=True)

        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except Exception as e:
            print(f"[CWA] networkidle timeout/skip: {e!r}", flush=True)
        print(f"[CWA] done; url={page.url!r}; submitted={submitted}", flush=True)


class WaitForUrlContainsAction(BaseAction):
    type: Literal["WaitForUrlContainsAction"] = "WaitForUrlContainsAction"
    needle: str
    timeout_ms: int = 5000

    async def execute(self, page, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("WaitForUrlContainsAction requires a Playwright page")
        import time
        end = time.time() + self.timeout_ms / 1000.0
        while time.time() < end:
            if self.needle in page.url:
                return
            await page.wait_for_timeout(100)
        raise RuntimeError(f"URL did not contain {self.needle!r} within {self.timeout_ms} ms (last url: {page.url!r})")



class DebugDumpDomAction(BaseAction):
    type: Literal["DebugDumpDomAction"] = "DebugDumpDomAction"
    label: Optional[str] = None

    async def execute(self, page, backend_service, web_agent_id: str):
        try:
            html = await page.evaluate("document.body.outerHTML")
            label = self.label or "dom_dump"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dir_path = os.path.abspath("dom_snapshots")
            os.makedirs(dir_path, exist_ok=True)
            filename = os.path.join(dir_path, f"{label}_{timestamp}.html")

            print(f"[DEBUG] Writing DOM snapshot to: {filename}")
            with open(filename, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"[DEBUG DOM DUMP] Success: {filename}")

        except Exception as e:
            print(f"[ERROR] Failed to write DOM snapshot: {e}")

class LogUrlAction(BaseAction):
    type: Literal["LogUrlAction"] = "LogUrlAction"
    label: str | None = None

    async def execute(self, page, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("LogUrlAction requires a Playwright page")
        print(f"[LogUrl] label={self.label!r} url={page.url}", flush=True)

# class WaitForNavigationAction(BaseAction):
#     type: Literal["WaitForNavigationAction"] = "WaitForNavigationAction"

#     async def execute(self, page, backend_service, web_agent_id: str):
#         await page.wait_for_load_state("load")
#         print(f"[DEBUG] Current URL after navigation: {page.url}")


class LogFormDataAction(BaseActionWithSelector):
    type: Literal["LogFormDataAction"] = "LogFormDataAction"
    label: Optional[str] = None

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("LogFormDataAction requires a Playwright page")

        sel = self.get_playwright_selector()
        locator = page.locator(sel)
        cnt = await locator.count()
        if cnt == 0:
            print(f"[FormData] {self.label or ''} NO FORM for {sel!r}", flush=True)
            return

        print(f"[FormData] {self.label or ''} locator={sel!r} count={cnt}", flush=True)
        info = await locator.first.evaluate("""
            (form) => {
              const data = new FormData(form);
              const qs = new URLSearchParams(data).toString();
              return {
                tag: form.tagName.toLowerCase(),
                action: form.getAttribute('action') || '/',
                method: (form.getAttribute('method') || 'GET').toUpperCase(),
                qs
              };
            }
        """)
        print(f"[FormData] info={info}", flush=True)



class DispatchChangeAction(BaseActionWithSelector):
    type: Literal["DispatchChangeAction"] = "DispatchChangeAction"

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel = self.get_playwright_selector()
        await page.evaluate("""
            (xpath) => {
              const it = document.evaluate(xpath, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null);
              const el = it.singleNodeValue;
              if (el) {
                const ev = new Event('change', { bubbles: true });
                el.dispatchEvent(ev);
              }
            }
        """, sel)
        print(f"[DispatchChange] fired 'change' on {sel!r}", flush=True)

class NavigateWithQueryAction(BaseActionWithSelector):
    type: Literal["NavigateWithQueryAction"] = "NavigateWithQueryAction"
    timeout_ms: int = 5000  # optional settle

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("NavigateWithQueryAction requires a Playwright page")

        sel = self.get_playwright_selector()
        locator = page.locator(sel)
        count = await locator.count()
        if count == 0:
            print(f"[NavWithQuery] NO ELEMENT for {sel!r}", flush=True)
            return

        # Get form serialization info from the DOM (this is JS inside evaluate)
        info = await locator.first.evaluate("""
            (form) => {
              const data = new FormData(form);
              const qs = new URLSearchParams(data).toString();
              const action = form.getAttribute('action') || window.location.pathname || '/';
              const method = (form.getAttribute('method') || 'GET').toUpperCase();
              return { qs, action, method };
            }
        """)

        # --- Python from here on ---
        if not isinstance(info, dict):
            print(f"[NavWithQuery] Unexpected evaluate() result: {info!r}", flush=True)
            return

        method = info.get("method", "GET")
        action = info.get("action") or "/"
        qs = info.get("qs") or ""

        if method == "GET":
            url = action + ("?" + qs if qs else "")
            print(f"[NavWithQuery] goto {url}", flush=True)
            await page.goto(url)
            try:
                await page.wait_for_load_state("networkidle", timeout=self.timeout_ms)
                print("[NavWithQuery] networkidle reached", flush=True)
            except Exception as e:
                print(f"[NavWithQuery] networkidle skipped/timeout: {e!r}", flush=True)
        else:
            print(f"[NavWithQuery] method is {method!r}; not navigating (only GET supported)", flush=True)


class SubmitViaButtonAction(BaseActionWithSelector):
    type: Literal["SubmitViaButtonAction"] = "SubmitViaButtonAction"
    timeout_ms: int = 5000

    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        if page is None:
            raise RuntimeError("SubmitViaButtonAction requires a Playwright page")

        print(f"[SubmitViaButton] START url={page.url!r}", flush=True)

        # Resolve the form
        form_sel = self.get_playwright_selector()
        form = page.locator(form_sel)
        count = await form.count()
        if count == 0:
            print(f"[SubmitViaButton] NO FORM for {form_sel!r}", flush=True)
            return
        print(f"[SubmitViaButton] form locator={form_sel!r} count={count}", flush=True)

        # Prefer a real submit control inside the form
        submit = form.locator("input[type='submit'], button[type='submit'], button:not([type])")
        if await submit.count() > 0:
            # Try the “press Enter” (mirrors your manual success case)
            try:
                await submit.first.focus()
                await submit.first.press("Enter")
                print("[SubmitViaButton] pressed Enter on submit control", flush=True)
            except Exception as e:
                print(f"[SubmitViaButton] press Enter failed: {e!r}; trying click()", flush=True)
                try:
                    await submit.first.click()
                    print("[SubmitViaButton] clicked submit control", flush=True)
                except Exception as e2:
                    print(f"[SubmitViaButton] click failed: {e2!r}", flush=True)
        else:
            # No control — call requestSubmit/submit on the form
            try:
                await form.first.evaluate("""
                    (el) => {
                      if (el.requestSubmit) el.requestSubmit();
                      else el.submit();
                    }
                """)
                print("[SubmitViaButton] invoked form.requestSubmit()/submit()", flush=True)
            except Exception as e:
                print(f"[SubmitViaButton] form evaluate submit failed: {e!r}", flush=True)

        # Wait briefly for navigation or query-string update
        try:
            await page.wait_for_load_state("networkidle", timeout=self.timeout_ms)
        except Exception:
            pass

        print(f"[SubmitViaButton] AFTER attempts url={page.url!r}", flush=True)



# --- Debug: log current <select> state (value + options)
class LogSelectStateAction(BaseActionWithSelector):
    type: Literal["LogSelectStateAction"] = "LogSelectStateAction"

    @log_action("LogSelectState")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel = self.get_playwright_selector()
        locator = page.locator(sel)

        cnt = await locator.count()
        if cnt == 0:
            print(f"[LogSelect] NO ELEMENT for {sel!r}", flush=True)
            return

        info = await locator.first.evaluate("""
            (el) => ({
                tag: el.tagName.toLowerCase(),
                id: el.id || null,
                name: el.name || null,
                value: el.value,
                options: Array.from(el.options).map(o => ({
                    text: o.textContent.trim(),
                    value: o.value,
                    selected: o.selected
                }))
            })
        """)
        print(f"[LogSelect] {sel!r} value={info.value!r} "
              f"options={[ (o.value, o.text, o.selected) for o in info.options ]}",
              flush=True)

# --- Force the <select> to a target (by text or by value), dispatching events
class ForceSelectValueAction(BaseActionWithSelector):
    type: Literal["ForceSelectValueAction"] = "ForceSelectValueAction"
    target_text: str | None = None
    target_value: str | None = None
    timeout_ms: int = 1000  # optional tiny settle

    @log_action("ForceSelectValue")
    async def execute(self, page: Page | None, backend_service, web_agent_id: str):
        sel = self.get_playwright_selector()
        locator = page.locator(sel)

        cnt = await locator.count()
        if cnt == 0:
            print(f"[ForceSelect] NO ELEMENT for {sel!r}", flush=True)
            return

        # Try by value first (if provided), else by visible text.
        target_value = self.target_value
        target_text  = self.target_text

        matched = await locator.first.evaluate("""
            (el, target) => {
              const opts = Array.from(el.options);
              const byVal = target.target_value
                ? opts.find(o => o.value === target.target_value)
                : null;

              const byText = (!byVal && target.target_text)
                ? opts.find(o => (o.textContent || '').trim() === target.target_text)
                : null;

              const pick = byVal || byText;
              if (!pick) return {ok:false, reason:'no match', current: el.value};

              el.value = pick.value;        // update selection
              el.dispatchEvent(new Event('input',  {bubbles:true}));
              el.dispatchEvent(new Event('change', {bubbles:true}));
              return {ok:true, chosen: pick.value, current: el.value};
            }
        """, {"target_value": target_value, "target_text": target_text})

        if not matched or not matched.get("ok"):
            print(f"[ForceSelect] FAILED to match value={target_value!r} "
                  f"text={target_text!r} (current={matched and matched.get('current')!r})",
                  flush=True)
            return

        print(f"[ForceSelect] selected value={matched['chosen']!r} "
              f"(current={matched['current']!r})", flush=True)

        # small settle so any bound handlers run
        await page.wait_for_timeout(self.timeout_ms)


# -------------------------------------------------------------------
# Union Type to Handle All Actions by Discriminator
# -------------------------------------------------------------------

AllActionsUnion = Annotated[
    ClickAction
    | DoubleClickAction
    | NavigateAction
    | TypeAction
    | SelectAction
    | HoverAction
    | WaitAction
    | ScrollAction
    | SubmitAction
    | AssertAction
    | DragAndDropAction
    | ScreenshotAction
    | SendKeysIWAAction
    | GetDropDownOptionsAction
    | SelectDropDownOptionAction
    | UndefinedAction
    | IdleAction
    | SleepAction
    | ClickAndWaitAction
    | LogUrlAction
    | LogFormDataAction
    | DispatchChangeAction
    | SubmitViaButtonAction,
    Field(discriminator="type"),
]


# -------------------------------------------------------------------
# MAPS (as requested, appended at the end)
# -------------------------------------------------------------------

ACTION_CLASS_MAP_LOWER = {
    "click": ClickAction,
    "type": TypeAction,
    "hover": HoverAction,
    "navigate": NavigateAction,
    "dragAndDrop": DragAndDropAction,
    "submit": SubmitAction,
    "doubleClick": DoubleClickAction,
    "scroll": ScrollAction,
    "screenshot": ScreenshotAction,
    "wait": WaitAction,
    "assert": AssertAction,
    "select": SelectAction,
    "idle": IdleAction,
    "undefined": UndefinedAction,
    "sendkeysiwa": SendKeysIWAAction,
    "getdropdownoptions": GetDropDownOptionsAction,
    "selectdropdownoption": SelectDropDownOptionAction,
    "sleep": SleepAction,
    "clickandwait": ClickAndWaitAction,
    "logurl": LogUrlAction,
    "logformdata": LogFormDataAction,
    "dispatchchange": DispatchChangeAction,
    "navigatewithquery": NavigateWithQueryAction,
    "submitviabutton": SubmitViaButtonAction,
    "logselectstate": LogSelectStateAction,
    "forceselectvalue": ForceSelectValueAction,
}

ACTION_CLASS_MAP_CAPS = {
    "ClickAction": ClickAction,
    "TypeAction": TypeAction,
    "HoverAction": HoverAction,
    "NavigateAction": NavigateAction,
    "DragAndDropAction": DragAndDropAction,
    "SubmitAction": SubmitAction,
    "DoubleClickAction": DoubleClickAction,
    "ScrollAction": ScrollAction,
    "ScreenshotAction": ScreenshotAction,
    "WaitAction": WaitAction,
    "AssertAction": AssertAction,
    "SelectAction": SelectAction,
    "IdleAction": IdleAction,
    "UndefinedAction": UndefinedAction,
    "SendKeysIWAAction": SendKeysIWAAction,
    "GetDropDownOptionsAction": GetDropDownOptionsAction,
    "SelectDropDownOptionAction": SelectDropDownOptionAction,
    "SleepAction": SleepAction,
    "ClickAndWaitAction": ClickAndWaitAction,
    "LogUrlAction": LogUrlAction,
    "LogFormDataAction": LogFormDataAction,
    "DispatchChangeAction": DispatchChangeAction,
    "NavigateWithQueryAction": NavigateWithQueryAction,
    "SubmitViaButtonAction": SubmitViaButtonAction,
    "LogSelectStateAction": LogSelectStateAction,
    "ForceSelectValueAction": ForceSelectValueAction,
}

ACTION_CLASS_MAP = {**ACTION_CLASS_MAP_CAPS, **ACTION_CLASS_MAP_LOWER}

