"""Zero-loss paged memory — the "Lost in the Middle" mitigation.

THE RISK (primary, documented): once a live prompt exceeds roughly 30k-50k
tokens, LLM recall accuracy drops sharply even when the context window
technically fits 1M+ tokens (attention degradation: items parked in the
middle of a long prompt are effectively invisible). A JIT engine that
fetches a genuinely large payload (a 60k-token file body, a giant tool
schema, a long system-prompt section, a session memory block) would either
(a) dump the blob into the step context -> attention degradation, or
(b) drop it at the token budget -> the agent loses the item entirely.

THE DESIGN — a paged ledger with a zero-loss guarantee:

  1. NEVER SUMMARIZE STORED MEMORY. Summaries are lossy by construction;
     they are banned from the recall path. Every byte of every stored item
     remains available VERBATIM, addressed by (item_id, page_number).
     "".join(pages) == content byte-for-byte, always, by construction.

  2. LEDGER, NOT BLOB, IN THE LIVE PROMPT. An oversized item enters the
     step context as a compact manifest (id, name, kind, sha256 of the
     full content, page count, token count) plus its first page. The
     manifest is a table of contents the model addresses BY POINTER —
     the model is never asked to "remember" what sits in the middle of a
     huge blob, which is exactly the ability that degrades.

  3. INTEGRITY IS CHECKED, NOT ASSUMED. The manifest pins sha256 of the
     full content AND of every page. Every page fetch re-hashes the slice
     and refuses to serve on mismatch. A grain of memory cannot be lost
     or corrupted SILENTLY — it either arrives byte-exact or the failure
     is loud.

  4. ATTENTION BUDGET IS A HARD GUARD. The assembled step prompt (ledger
     + pages + small items + current turn) stays under
     attention_budget_tokens (default 24576, deliberately below the
     ~30k degradation threshold). When over budget the engine degrades
     by dropping PAGES first, then WHOLE SMALL ITEMS largest-first
     (many small items can sum past the ceiling on their own) — both
     stay exactly fetchable later; never by editing, truncating or
     summarizing bytes.

  5. EDGE ANCHORING. The ledger and pages render at the TOP of the
     assembled prompt (primacy edge) and the current turn at the very
     end (recency edge); nothing critical is parked in the middle
     positions where attention is weakest.

Determinism: page boundaries are a pure function of (content,
page_tokens) — same input, same pages, same digests, across processes
and runs. Token estimates use len(text)//4, the same convention as the
rest of the engine (blocks_to_items).

This module is a LEAF (stdlib only): the compiler imports it for budget
accounting, the engine imports it for delivery and recall.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

PAGE_TOKENS_DEFAULT = 2048          # page size (tokens) — items larger than
                                    # this are paged at delivery
ATTENTION_BUDGET_DEFAULT = 24576    # hard ceiling for the assembled step
                                    # prompt; < the ~30k degradation onset
LEDGER_TOKENS = 48                  # per-item manifest overhead estimate
                                    # (conservative; used in cost accounting)


def est_tokens(text: str) -> int:
    """Deterministic token estimate, engine convention (len // 4)."""
    return max(1, len(text) // 4)


def effective_window_tokens(item_tokens: int,
                            page_tokens: int = PAGE_TOKENS_DEFAULT) -> int:
    """What an item actually costs INSIDE the live window once paging may
    deliver it as manifest + first page. Used by the compiler's budget trim
    so a genuinely needed large item is no longer dropped whole: its
    in-window cost is one page, not the full blob."""
    if item_tokens <= page_tokens:
        return item_tokens
    return LEDGER_TOKENS + min(page_tokens, item_tokens)


@dataclass
class PageManifest:
    """The compact, always-in-window table-of-contents entry."""
    item_id: str
    name: str
    kind: str
    sha256: str                    # sha256 of the FULL verbatim content
    n_pages: int
    page_tokens: list[int] = field(default_factory=list)
    page_digests: list[str] = field(default_factory=list)
    total_tokens: int = 0

    def render(self, in_window: bool = True) -> str:
        # in_window is the HONEST status of this item's p1 page block in
        # the assembled prompt. The attention guard
        # (engine/runtime.begin_step) re-renders the ledger AFTER trimming
        # with in_window=False for trimmed items — the line must never
        # claim a page is in-window when it is not (the 2026-11-18
        # reversal of the pinned stale-claim behavior; pinned by
        # t_recall_ledger_honest_after_page_trim). The trimmed variant is
        # deliberately SHORTER than the in-window variant, so a ledger
        # cost estimated before the guard remains an upper bound.
        if in_window:
            tail = (f"(in-window: p1; fetch exact pages with "
                    f"fetch_pages(\"{self.item_id}\", [page, ...]))")
        else:
            tail = (f"(p1 trimmed this step; "
                    f"fetch_pages(\"{self.item_id}\", [1]) restores it)")
        return (f"  {self.item_id} {self.kind} {self.name} "
                f"sha256={self.sha256[:12]} pages={self.n_pages} "
                f"tokens={self.total_tokens} {tail}")


@dataclass
class PagedItem:
    manifest: PageManifest
    pages: list[str]               # verbatim slices; join == original


def _split_pages(content: str, page_tokens: int) -> list[str]:
    """Deterministic, byte-exact paging.

    Lines accumulate into a page while the estimate stays within
    page_tokens; a single line longer than a whole page is hard-split at
    page boundaries. splitlines(keepends=True) preserves every byte, so
    "".join(pages) == content holds for ANY input, including empty
    content, no trailing newline, and non-UTF-8-safe unicode.
    """
    if content == "":
        return [""]
    pages: list[str] = []
    cur: list[str] = []
    cur_est = 0
    hard_chars = page_tokens * 4
    for line in content.splitlines(keepends=True):
        while len(line) > hard_chars:
            if cur:
                pages.append("".join(cur))
                cur, cur_est = [], 0
            pages.append(line[:hard_chars])
            line = line[hard_chars:]
        add = max(1, len(line) // 4)
        if cur and cur_est + add > page_tokens:
            pages.append("".join(cur))
            cur, cur_est = [], 0
        cur.append(line)
        cur_est += add
    if cur or not pages:
        pages.append("".join(cur))
    return pages


def page_content(content: str, item_id: str, name: str, kind: str,
                 page_tokens: int = PAGE_TOKENS_DEFAULT) -> PagedItem:
    """Page a payload verbatim. Pure: same inputs -> identical pages."""
    pages = _split_pages(content, page_tokens)
    manifest = PageManifest(
        item_id=item_id, name=name, kind=kind,
        sha256=hashlib.sha256(content.encode("utf-8", "surrogatepass")
                              ).hexdigest(),
        n_pages=len(pages),
        page_tokens=[est_tokens(p) for p in pages],
        page_digests=[hashlib.sha256(p.encode("utf-8", "surrogatepass"))
                      .hexdigest() for p in pages],
        total_tokens=est_tokens(content))
    return PagedItem(manifest=manifest, pages=pages)


def verify_paged(paged: PagedItem) -> bool:
    """Byte-exact integrity gate: full-content digest AND per-page digests
    must all recompute. False = do not serve a single byte."""
    m = paged.manifest
    joined = "".join(paged.pages)
    if hashlib.sha256(joined.encode("utf-8", "surrogatepass")
                      ).hexdigest() != m.sha256:
        return False
    if len(paged.pages) != m.n_pages:
        return False
    for page, digest in zip(paged.pages, m.page_digests):
        if hashlib.sha256(page.encode("utf-8", "surrogatepass")
                          ).hexdigest() != digest:
            return False
    return True


def verify_page(paged: PagedItem, page_no: int) -> bool:
    """Digest check for ONE page (the per-fetch gate)."""
    m = paged.manifest
    if not (1 <= page_no <= m.n_pages):
        return False
    page = paged.pages[page_no - 1]
    return (hashlib.sha256(page.encode("utf-8", "surrogatepass")
                           ).hexdigest() == m.page_digests[page_no - 1])


def render_ledger(manifests: list[PageManifest],
                  in_window: set[str] | None = None) -> str:
    """The in-window ledger block: one line per paged item. This is the
    ONLY thing an oversized item costs by default — a pointer, not a
    blob.

    in_window (optional): item ids whose p1 page block survived the
    attention guard. Ids outside the set render the honest 'p1 trimmed'
    tail instead of claiming in-window presence. Default None = all
    in-window (correct for the fetch_hidden_context path, where p1 IS
    served alongside this ledger)."""
    lines = ["PAGED MEMORY LEDGER — large items below are held VERBATIM in "
             "the paged store. Nothing is summarized; nothing is lost. "
             "Each entry lists its sha256, page count and token count. "
             "Page 1 of each item is in-window; load any other exact page "
             "with fetch_pages(item_id, [page_no, ...])."]
    lines.extend(m.render(in_window=(in_window is None
                                     or m.item_id in in_window))
                 for m in manifests)
    return "\n".join(lines)


def render_page(manifest: PageManifest, page_no: int, text: str) -> str:
    """Render one page with its provenance header (raw slice follows)."""
    return (f"[{manifest.item_id} page {page_no}/{manifest.n_pages}] "
            f"{manifest.kind}: {manifest.name} "
            f"(sha256={manifest.page_digests[page_no - 1][:12]}, "
            f"verbatim slice — full item sha256={manifest.sha256[:12]})\n"
            f"{text}")
