"""Keep Streamlit form/widget names disjoint from stored application results."""
import ast
from pathlib import Path


def test_workspace_form_keys_do_not_overlap_result_state():
    root = Path(__file__).resolve().parents[1] / "src/argus"
    source = ast.Module(body=[node for name in ("app.py", "research_ui.py", "ui_components.py")
                              for node in ast.parse((root / name).read_text()).body], type_ignores=[])
    forms, state = set(), set()
    for node in ast.walk(source):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "form" and node.args and isinstance(node.args[0], ast.Constant):
                forms.add(node.args[0].value)
            owner = node.func.value
            if (isinstance(owner, ast.Attribute) and owner.attr == "session_state"
                    and node.args and isinstance(node.args[0], ast.Constant)):
                state.add(node.args[0].value)
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "session_state" and isinstance(node.slice, ast.Constant)):
            state.add(node.slice.value)
    assert "form_investigation" in forms
    assert "result_investigation" in state
    assert not forms & state
