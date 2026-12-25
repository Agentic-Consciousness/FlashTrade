"""Keep the resolved HTTP stack compatible with the patched urllib3 line."""

from importlib.metadata import version

from packaging.version import Version


def test_installed_urllib3_security_floor() -> None:
    # A transitive SDK previously required urllib3 <2 despite our HTTP requirements.
    assert Version(version("urllib3")) >= Version("2.8.0")
