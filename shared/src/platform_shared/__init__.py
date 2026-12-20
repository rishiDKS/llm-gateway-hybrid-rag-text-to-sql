"""Shared package imported by all three project folders in this workspace.

Only stable contracts live here: path discovery, HTTP clients for the gateway
and retriever, and metric helpers. Project-specific logic stays inside each
project. The package lives in ``shared/`` and is installed editable alongside
the three projects (``pip install -e ./shared``), so each project declares a
``platform-shared`` dependency and nothing is copied into project folders.
"""

from .clients import GatewayClient, LLMClientError, LLMResponse, RetrieverClient, RetrieverError
from .metrics import bootstrap_ci, mrr, ndcg_at_k, percentile, recall_at_k, summarize_latencies
from .paths import find_repo_root

__all__ = [
    "GatewayClient",
    "LLMClientError",
    "LLMResponse",
    "RetrieverClient",
    "RetrieverError",
    "bootstrap_ci",
    "find_repo_root",
    "mrr",
    "ndcg_at_k",
    "percentile",
    "recall_at_k",
    "summarize_latencies",
]
