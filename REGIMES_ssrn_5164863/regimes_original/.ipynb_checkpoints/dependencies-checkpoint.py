"""
Dependency checks for regimes_original.
"""

from importlib import import_module


REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "yfinance": "yfinance",
    "pandas_datareader": "pandas_datareader",
}


def check_regimes_original_dependencies():
    """
    Verify that all required packages are installed.

    Returns
    -------
    bool
        True if all packages are available.
    """

    missing = []

    print("Checking REGIMES Original dependencies")
    print("-" * 45)

    for package_name, module_name in REQUIRED_PACKAGES.items():
        try:
            module = import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"✓ {package_name:<20} {version}")
        except ImportError:
            print(f"✗ {package_name}")
            missing.append(package_name)

    print()

    if missing:
        print("Missing packages:")
        for package in missing:
            print(f"  - {package}")

        return False

    print("All dependencies available.")

    return True