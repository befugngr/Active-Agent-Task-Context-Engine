"""Static compiler: wipe + candidate pre-filter + policy enforcement + assembly."""
from .catalog import Catalog, CatalogItem, MAX_DIRECT, cosine, prefilter
from .context import CompiledContext, StepState, compile_step_context
from .paging import (ATTENTION_BUDGET_DEFAULT, LEDGER_TOKENS, PageManifest,
                     PagedItem, PAGE_TOKENS_DEFAULT, effective_window_tokens,
                     est_tokens, page_content, render_ledger, render_page,
                     verify_page, verify_paged)
from .policy import (DeveloperPolicy, EnforcedSelection, MemoryBlock,
                     blocks_for_phase, blocks_to_items, enforce)

__all__ = [
    "Catalog", "CatalogItem", "MAX_DIRECT", "cosine", "prefilter",
    "CompiledContext", "StepState", "compile_step_context",
    "DeveloperPolicy", "EnforcedSelection", "MemoryBlock", "blocks_for_phase",
    "blocks_to_items", "enforce",
    "ATTENTION_BUDGET_DEFAULT", "LEDGER_TOKENS", "PageManifest", "PagedItem",
    "PAGE_TOKENS_DEFAULT", "effective_window_tokens", "est_tokens",
    "page_content", "render_ledger", "render_page", "verify_page",
    "verify_paged",
]
