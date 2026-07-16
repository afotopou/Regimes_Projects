"""
Dependency diagnostics for the regimes_original package.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class DependencyResult:
    package_name: str
    module_name: str
    installed: bool
    version: str | None
    location: str | None
    error: str | None


REQUIRED_DEPENDENCIES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "yfinance": "yfinance",
    "pandas-datareader": "pandas_datareader",
}


def check_regimes_original_dependencies(
    *,
    raise_on_missing: bool = False,
) -> dict[str, DependencyResult]:
    """
    Check required packages in the currently running Python interpreter.

    Parameters
    ----------
    raise_on_missing : bool, default False
        Raise ImportError when one or more dependencies cannot be imported.

    Returns
    -------
    dict[str, DependencyResult]
        Results keyed by package name.
    """
    print("REGIMES Original dependency check")
    print("=" * 60)
    print(f"Python executable: {sys.executable}")
    print("-" * 60)

    results: dict[str, DependencyResult] = {}
    missing: list[str] = []

    for package_name, module_name in REQUIRED_DEPENDENCIES.items():
        try:
            module = importlib.import_module(module_name)
            version = str(getattr(module, "__version__", "unknown"))
            location = getattr(module, "__file__", None)
            result = DependencyResult(
                package_name,
                module_name,
                True,
                version,
                str(location) if location is not None else None,
                None,
            )
            print(f"OK      {package_name:<20} {version}")
        except Exception as error:
            result = DependencyResult(
                package_name,
                module_name,
                False,
                None,
                None,
                f"{type(error).__name__}: {error}",
            )
            missing.append(package_name)
            print(f"MISSING {package_name:<20} {result.error}")

        results[package_name] = result

    print("-" * 60)

    if missing:
        print("Missing packages:", ", ".join(missing))
        print("Install into this exact kernel with:")
        print(f'"{sys.executable}" -m pip install ' + " ".join(missing))
    else:
        print("All required dependencies are available.")

    if missing and raise_on_missing:
        raise ImportError(
            "Missing regimes_original dependencies: " + ", ".join(missing)
        )

    return results
