"""Release metadata agrees with itself: CITATION.cff and pyproject.toml carry one version,
CITATION's date-released is a real date, and requirements.txt lists the same runtime
dependencies as pyproject.toml. Git-free, so it also runs inside the extracted supplement.

Read TOML with the standard library and check the citation fields without PyYAML."""
import datetime
import os
import re
import tomllib

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
        return fh.read()


def _pyproject_version() -> str:
    return tomllib.loads(_read("pyproject.toml"))["project"]["version"]


def _cff_field(field: str) -> str:
    m = re.search(rf'^{field}:\s*"?([^"\n]+?)"?\s*$', _read("CITATION.cff"), re.M)
    assert m, f"CITATION.cff has no {field} line"
    return m.group(1)


def _pyproject_dependencies() -> set[str]:
    return set(tomllib.loads(_read("pyproject.toml"))["project"]["dependencies"])


def _requirements() -> set[str]:
    lines = (ln.split("#", 1)[0].strip() for ln in _read("requirements.txt").splitlines())
    return {ln for ln in lines if ln and not ln.startswith("-")}


def test_citation_version_equals_pyproject():
    assert _cff_field("version") == _pyproject_version()


def test_citation_date_released_is_a_date():
    datetime.date.fromisoformat(_cff_field("date-released"))


def test_requirements_and_pyproject_list_the_same_dependencies():
    assert _requirements() == _pyproject_dependencies()
    assert any(dep.startswith("threadpoolctl>=") for dep in _pyproject_dependencies())


def test_supported_install_has_security_floors():
    manifest = tomllib.loads(_read("pyproject.toml"))
    assert manifest["project"]["requires-python"] == ">=3.11"
    assert {"filelock>=4.3.0", "Pillow>=13.0.0", "setuptools>=84.1.0"} <= _pyproject_dependencies()
    assert "setuptools>=84.1.0" in manifest["build-system"]["requires"]
