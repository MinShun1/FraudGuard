"""FraudGuard: fraud detection for bank account applications (portfolio project)."""

import os
from importlib.metadata import PackageNotFoundError, version

# Privacy defaults. MLflow 3 sends anonymous usage telemetry unless MLFLOW_DISABLE_TELEMETRY is
# set, and logs an "agent hint" line on import. Both are switched off here unless the user has
# set the variables explicitly (setdefault never overrides an existing value).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

try:
    __version__ = version("fraudguard")
except PackageNotFoundError:  # pragma: no cover - source tree without an installed package
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
