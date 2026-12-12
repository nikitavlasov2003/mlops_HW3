from threading import Lock

import mlflow

_tracing_lock = Lock()
_tracing_configured = False


def configure_tracing():
    global _tracing_configured
    with _tracing_lock:
        if not _tracing_configured:
            mlflow.set_experiment("nimbus-support")
            _tracing_configured = True
