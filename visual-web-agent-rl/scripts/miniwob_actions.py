"""Action schema, tool instructions, and BrowserGym dispatch for MiniWoB++."""

import json

from run_qwen_click_test import COORDINATE_MAX, POINT_SCHEMA, parse_click_point


POINT_FIELDS = POINT_SCHEMA["properties"]
OFFSET = {"type": "integer", "minimum": -1000, "maximum": 1000}
KEYS = (
    "Tab", "Shift+Tab", "Enter", "Space", "Escape", "Backspace", "Delete",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown",
    "ControlOrMeta+a",
)
ARGUMENTS = {
    "click": {"target": {"type": "string", "minLength": 1, "maxLength": 64}, **POINT_FIELDS},
    "type": {"text": {"type": "string", "minLength": 1}},
    "press": {"key": {"enum": list(KEYS)}},
    "scroll": {**POINT_FIELDS, "dx": OFFSET, "dy": OFFSET},
    "drag": {
        "from_x": POINT_FIELDS["x"], "from_y": POINT_FIELDS["y"],
        "to_x": POINT_FIELDS["x"], "to_y": POINT_FIELDS["y"],
    },
    "move": POINT_FIELDS,
}
ACTION_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "properties": {"action": {"const": name}, **fields},
            "required": ["action", *fields],
            "additionalProperties": False,
        }
        for name, fields in ARGUMENTS.items()
    ]
}

TOOL_INSTRUCTIONS = (
    "Choose one next action from the tools below using the task, screenshot, and action history.\n"
    f"All screen points use coordinates from 0 to {COORDINATE_MAX} across the full screenshot."
    f" Top left is (0, 0) and bottom right is ({COORDINATE_MAX}, {COORDINATE_MAX}).\n"
    "- click(target, x, y): left-click the center of a visible element. Use its visible label"
    " as target, or a short description if unlabeled.\n"
    "- type(text): enter exact text into the focused editable field without submitting."
    " If the field is not focused, click it first.\n"
    f"- press(key): press a key. Allowed keys: {', '.join(KEYS)}.\n"
    "- scroll(x, y, dx, dy): scroll over the point (x, y). dx and dy are signed screenshot pixels,"
    " from -1000 to 1000. Positive dx scrolls right, positive dy scrolls down."
    " Use 0 for an axis you do not want to scroll.\n"
    "- drag(from_x, from_y, to_x, to_y): press at the start point, move to the end point, and release.\n"
    "- move(x, y): move the pointer to hover at a point without clicking.\n"
    "Verify the effects of prior actions in the current screenshot."
    " Return only one JSON object with action and the chosen tool's arguments."
)


def screenshot_point(x, y, screenshot_size):
    _, px, py = parse_click_point({"x": x, "y": y}, screenshot_size)
    return px, py


def parse_action(raw_output, screenshot_size):
    decision = json.loads(raw_output)
    if not isinstance(decision, dict):
        raise ValueError("expected a JSON object with an action")
    name = decision.get("action")
    if not isinstance(name, str) or name not in ARGUMENTS:
        raise ValueError(f"expected one of these actions: {', '.join(ARGUMENTS)}")
    if decision.keys() != {"action", *ARGUMENTS[name]}:
        raise ValueError(f"{name} requires exactly these arguments: {', '.join(ARGUMENTS[name])}")

    if name == "click":
        point = {field: decision[field] for field in ARGUMENTS[name]}
        _, x, y = parse_click_point(point, screenshot_size, with_target=True)
        return decision, f"mouse_click({x}, {y})"
    if name == "type":
        text = decision["text"]
        if not isinstance(text, str) or not text:
            raise ValueError("type requires non-empty text")
        return decision, f"keyboard_type({text!r})"
    if name == "press":
        key = decision["key"]
        if key not in KEYS:
            raise ValueError("unsupported key")
        return decision, f"keyboard_press({key!r})"
    if name == "drag":
        x1, y1 = screenshot_point(decision["from_x"], decision["from_y"], screenshot_size)
        x2, y2 = screenshot_point(decision["to_x"], decision["to_y"], screenshot_size)
        return decision, f"mouse_drag_and_drop({x1}, {y1}, {x2}, {y2})"

    x, y = screenshot_point(decision["x"], decision["y"], screenshot_size)
    if name == "move":
        return decision, f"mouse_move({x}, {y})"

    dx, dy = decision["dx"], decision["dy"]
    if any(type(offset) is not int or not -1000 <= offset <= 1000 for offset in (dx, dy)):
        raise ValueError("scroll offsets must be integers in [-1000, 1000]")
    return decision, f"scroll_at({x}, {y}, {dx}, {dy})"
