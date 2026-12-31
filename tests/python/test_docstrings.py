"""The C++ classes carry Google-style docstrings, which ruff cannot see."""

import inspect
import re
from collections.abc import Iterator

import pytest

from fec_bench import _core


def public_members() -> Iterator[tuple[str, object]]:
    """Every public class, function, method and property of the extension."""
    for name, member in vars(_core).items():
        if name.startswith("_"):
            continue
        yield name, member
        if inspect.isclass(member) and not hasattr(member, "__members__"):  # enums have no methods
            for attribute, value in vars(member).items():
                if not attribute.startswith("_") or attribute == "__call__":
                    yield f"{name}.{attribute}", getattr(member, attribute, value)


def signature(function: object) -> tuple[set[str], str]:
    """Argument names and return type, from the first line that pybind11 writes."""
    first_line = (function.__doc__ or "").splitlines()[0]
    match = re.fullmatch(r"\w+\((.*)\) -> (.*)", first_line)
    if not match:  # a class that Python code cannot construct
        return set(), "None"
    return set(re.findall(r"(?:^|, )(\w+): ", match[1])) - {"self"}, match[2]


def documented_arguments(text: str) -> set[str]:
    """Names listed in the Args section."""
    section = re.search(r"^Args:\n((?: {4}.*\n?|\n)+)", text, re.MULTILINE)
    return set(re.findall(r"^ {4}(\w+): \S", section[1], re.MULTILINE)) if section else set()


@pytest.mark.parametrize(
    ("name", "member"), [pytest.param(*pair, id=pair[0]) for pair in public_members()]
)
def test_docstring_is_complete(name: str, member: object) -> None:
    # Act
    text = inspect.getdoc(member) or ""

    # Assert
    if isinstance(member, property):
        assert text, f"{name} has no docstring"
    elif inspect.isclass(member):
        assert text, f"{name} has no docstring"
        if "__init__" in vars(member) and not hasattr(member, "__members__"):
            assert documented_arguments(text) == signature(member.__init__)[0]
    else:
        arguments, returned = signature(member)
        summary = text.partition("\n\n")[2]
        assert summary, f"{name} has no docstring"
        assert documented_arguments(summary) == arguments
        assert ("\nReturns:\n" in summary) == (returned != "None")
