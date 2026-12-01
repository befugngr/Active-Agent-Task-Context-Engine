"""Dataset generator — hindsight-labeled examples in the frozen prompt format.

One example = one step. The USER prompt is built by the REAL compiler
(compiler.context.selector_prompt) — byte-identical to what production sends
the model. The ASSISTANT target is the hindsight label: the minimal item set
the step actually consumed (from the scripted trajectory), plus the next
step's set as preload_next, plus a one-line rationale.

Splits:
  train  : 12 non-held-out industries (synthetic) + git-toolset trajectories
           (real) + redis error texts (real)
  eval   : 4 held-out industries (synthetic, never in train) + the ENTIRE
           filesystem toolset (real, never in train, not even as a
           distractor) + cpython error texts
  stress : pool50 / cascading_errors / conflicting_overrides /
           multi_intent_turn edge cases (non-held-out industries + git only)

No API calls: generation is deterministic from the seeds in spec.py.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from compiler import (Catalog, CatalogItem, DeveloperPolicy,  # noqa: E402
                      MemoryBlock, StepState)
from compiler.context import selector_prompt  # noqa: E402
from validation.scenarios import generate_day  # noqa: E402
from . import sources, spec  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"

# Synthetic distractor tools for real-toolset scenarios (plausible dev tools
# that are NOT part of the real toolsets; content is clearly synthetic).
DISTRACTORS = [
    ("run_ci_tests", "tool", "Execute the CI test suite",
     "run_ci_tests(suite)\nRuns the named test suite and returns pass/fail "
     "counts. Synthetic helper entry for pipeline steps."),
    ("deploy_to_staging", "tool", "Deploy current branch to staging",
     "deploy_to_staging(branch)\nBuilds and deploys the branch to the "
     "staging cluster. Returns deployment URL and version tag."),
    ("open_ticket", "tool", "Open an internal ticket",
     "open_ticket(title, severity)\nCreates an internal incident ticket and "
     "returns its key."),
    ("query_metrics", "tool", "Query service metrics",
     "query_metrics(service, window)\nReturns latency/error-rate metrics "
     "for the service over the time window."),
    ("notify_channel", "tool", "Post a message to a team channel",
     "notify_channel(channel, message)\nPosts a message to the named team "
     "channel."),
    ("bump_version", "tool", "Bump the package version",
     "bump_version(part)\nIncrements major/minor/patch and commits the "
     "version file."),
    ("generate_changelog", "tool", "Generate a changelog from commits",
     "generate_changelog(since)\nProduces a markdown changelog from commit "
     "history since the given tag."),
    ("format_code", "tool", "Run the code formatter",
     "format_code(paths)\nRuns the formatter over the given paths and "
     "returns the diff summary."),
    ("typecheck", "tool", "Run static type checks",
     "typecheck(paths)\nRuns the type checker and returns diagnostics."),
    ("scan_dependencies", "tool", "Scan dependencies for vulnerabilities",
     "scan_dependencies()\nReturns CVE findings for the project's "
     "dependency graph."),
    ("rollback_deploy", "tool", "Roll back the last deployment",
     "rollback_deploy(target)\nRestores the previous deployment and "
     "returns its version."),
    ("sync_upstream", "tool", "Sync branch with upstream",
     "sync_upstream(branch)\nFetches and rebases onto the upstream "
     "tracking branch."),
]

# Second distractor pool (ops-themed) — rotates the *pattern* of irrelevant
# tools the model must learn to skip; schema variation is the point, never
# the same 12 names in every scenario.
DISTRACTORS_OPS = [
    ("rotate_credentials", "tool", "Rotate service credentials",
     "rotate_credentials(service)\nIssues new credentials for the service "
     "and invalidates the old ones."),
    ("snapshot_volume", "tool", "Snapshot a storage volume",
     "snapshot_volume(volume)\nTakes a point-in-time snapshot and returns "
     "its id."),
    ("drain_queue", "tool", "Drain a work queue",
     "drain_queue(queue)\nPulls all pending messages and returns them."),
    ("scale_replicas", "tool", "Scale a deployment",
     "scale_replicas(deployment, n)\nSets the replica count."),
    ("tail_audit_log", "doc", "Tail the audit log",
     "tail_audit_log(minutes)\nReturns audit events for the window."),
    ("rebuild_index", "tool", "Rebuild the search index",
     "rebuild_index()\nRecreates the search index from the source of "
     "truth."),
    ("purge_cache", "tool", "Purge the edge cache",
     "purge_cache(paths)\nInvalidates cached objects at the edge."),
    ("invite_user", "tool", "Invite a user to the workspace",
     "invite_user(email, role)\nSends a workspace invitation."),
    ("export_timeseries", "tool", "Export metrics as CSV",
     "export_timeseries(metric, window)\nReturns CSV rows for the metric."),
    ("freeze_release", "tool", "Freeze a release train",
     "freeze_release(train)\nBlocks new deployments to the train."),
    ("attach_runbook", "doc", "Attach a runbook to the incident",
     "attach_runbook(incident, runbook)\nLinks the runbook for responders."),
    ("archive_project", "tool", "Archive a finished project",
     "archive_project(project)\nMarks the project archived read-only."),
]

PERSONAS = {
    "train": ("devops_persona",
              "release engineer persona for a web platform",
              "You are the release engineer for a web platform. You value "
              "small, verified changes: inspect state, stage precisely, "
              "commit with clear messages, never force-push shared "
              "branches, and escalate on failed hooks."),
    "eval": ("fs_agent_persona",
             "filesystem agent persona for a documentation pipeline",
             "You are the files agent for a documentation pipeline. You "
             "read before writing, never delete without listing first, and "
             "keep archives intact."),
}


def _distractor_items(rng: random.Random, k: int) -> list[CatalogItem]:
    pool = DISTRACTORS if rng.random() < 0.5 else DISTRACTORS_OPS
    picks = rng.sample(pool, min(k, len(pool)))
    return [CatalogItem(id=f"X{i}", kind=kind, name=name,
                        description=desc, tokens=max(1, len(content) // 4),
                        content=content)
            for i, (name, kind, desc, content) in enumerate(picks, start=1)]


def _noise_items(rng: random.Random, count: int,
                 prefix: str = "N") -> list[CatalogItem]:
    words = ("archive", "minutes", "onboarding", "handbook", "retro",
             "playbook", "inventory", "bulletin", "digest", "memo")
    out = []
    for i in range(1, count + 1):
        w = words[(i - 1) % len(words)]
        content = (f"# {w} record {i}\nInternal {w} note {1000 + i}. "
                   f"Historical only; retained for record-keeping. No "
                   f"action items.")
        out.append(CatalogItem(id=f"{prefix}{i}", kind="doc",
                               name=f"{w}_record_{i:02d}",
                               description=f"internal {w} note, historical",
                               tokens=max(1, len(content) // 4),
                               content=content))
    return out


# ---------------------------------------------------------------- real
# Trajectory templates over real toolsets. Each step:
#   (phase, task, tools_used, outcome, is_error)
# tools_used = the minimal hindsight gold for that step.

GIT_TEMPLATES = [
    [("investigate", "check the working tree before the release cut",
      ["git_status", "git_diff_unstaged"],
      "working tree: 2 modified files (api/handler.py, api/tests.py); "
      "unstaged changes present", False),
     ("stage", "stage only the handler fix",
      ["git_add"],
      "staged api/handler.py; api/tests.py left unstaged", False),
     ("verify", "review what is staged before committing",
      ["git_diff_staged"],
      "staged diff: 14 lines in api/handler.py, fix only", False),
     ("commit", "commit the staged fix with a message",
      ["git_commit"],
      "commit created on branch release/2.7", False)],
    [("investigate", "find when the regression was introduced",
      ["git_log", "git_diff"],
      "last 20 commits listed; regression window narrowed to 4 commits",
      False),
     ("inspect", "look inside the suspect commit",
      ["git_show"],
      "commit a41f2e changed the retry loop bounds", False),
     ("branch", "create a fix branch from the bad commit",
      ["git_create_branch", "git_checkout"],
      "branch fix/retry-bounds created and checked out", False)],
    [("investigate", "review uncommitted changes in the repo",
      ["git_status", "git_diff_unstaged"],
      "3 modified files, no staged changes", False),
     ("summarize", "produce a summary of the working-tree changes",
      ["git_summarize_changes"],
      "summary: config drift in 2 files plus a reverted hotfix", False),
     ("commit", "draft and record a commit message for the staged set",
      ["git_commit_message", "git_add", "git_commit"],
      "changes staged and committed as 'config: realign retry defaults'",
      False)],
    [("investigate", "see where the feature branch diverged",
      ["git_branch", "git_log"],
      "feature/auth-rework diverged 11 commits ago", False),
     ("merge", "merge the feature branch into main",
      ["git_merge"],
      "ERROR: merge stopped on conflicts in auth/session.py — aborted, "
      "repository left as it was", True),
     ("recover", "inspect the conflicting file at both revisions and "
      "resolve outside git",
      ["git_show", "git_diff"],
      "conflict hunk identified: token refresh window; manual resolution "
      "prepared", False),
     ("finish", "stage the resolution and conclude the merge with a commit",
      ["git_add", "git_commit"],
      "merge concluded; commit records the resolution", False)],
    [("investigate", "check remotes before pushing the mirror",
      ["git_remote", "git_status"],
      "origin (fetch/push) and mirror (fetch) configured; tree clean",
      False),
     ("verify", "compare the branch against its upstream target",
      ["git_diff"],
      "branch is 3 commits ahead of origin/main, no behind", False),
     ("integrate", "fast-forward main to the branch head",
      ["git_checkout", "git_merge"],
      "main fast-forwarded to the branch head", False)],
    [("investigate", "unstage everything and restart the release cleanly",
      ["git_reset", "git_status"],
      "index cleared; working tree unchanged", False),
     ("inspect", "review the diff introduced since the last release tag",
      ["git_diff", "git_log"],
      "diff vs v2.6: 210 insertions, 44 deletions across 9 files", False),
     ("commit", "stage everything and commit the release",
      ["git_add", "git_commit"],
      "release/2.7 commit created", False)],
]

FS_TEMPLATES = [  # EVAL ONLY (held-out toolset)
    [("investigate", "understand the layout of the docs tree",
      ["list_directory", "get_file_info"],
      "docs/ has 3 subdirectories and 12 files; sizes listed", False),
     ("read", "read the two guide files that matter",
      ["read_multiple_files"],
      "guides fetched: install.md (140 lines), config.md (96 lines)",
      False),
     ("edit", "apply the version bump across the guides",
      ["edit_file"],
      "2 edits applied per guide: version strings updated", False)],
    [("investigate", "find every changelog fragment for this release",
      ["search_files", "directory_tree"],
      "changelogs/fragments: 7 *.md files found", False),
     ("read", "read the fragments to assemble the changelog",
      ["read_multiple_files", "read_text_file"],
      "7 fragments read; entries categorized", False),
     ("write", "write the assembled changelog",
      ["write_file"],
      "changelogs/2.7.md written", False)],
    [("investigate", "check where the media asset lives",
      ["search_files", "get_file_info"],
      "assets/logo-v3.png found; 412 KB, modified last week", False),
     ("read", "verify the image payload",
      ["read_media_file"],
      "base64 block returned with MIME type image/png", False),
     ("move", "move the old logo into the archive folder",
      ["move_file", "create_directory"],
      "logo-v2.png moved to archive/; archive/ created", False)],
    [("investigate", "measure the new docs bundle",
      ["list_directory_with_sizes"],
      "build/docs: 18 files, largest index.html at 220 KB", False),
     ("copy", "snapshot the build for the release",
      ["copy_file"],
      "index.html copied to release-snapshots/2.7-index.html", False),
     ("append", "record the snapshot in the release log",
      ["append_file"],
      "release log appended with the 2.7 entry", False)],
]

# ---- new real toolsets (fetched 2026-11-14; tool names are the REAL
# ---- names from the sources — grounding is verified in pipeline/verify.py)

FETCH_TEMPLATES = [  # mcp_fetch — web content pipeline
    [("research", "pull the pricing docs page",
      ["fetch"],
      "fetched pricing page: 4,900 chars of markdown, plans table starts "
      "at char 2100", False),
     ("continue", "read the rest of the plans table",
      ["fetch"],
      "fetched from start_index 2100: enterprise plan row and footnote "
      "retrieved", False),
     ("verify", "re-check the raw HTML for the footer disclaimer",
      ["fetch"],
      "raw fetch returned: footer disclaimer confirms annual billing "
      "option", False)],
    [("investigate", "check the public status page",
      ["fetch"],
      "status page fetched: one degraded component (edge cache), "
      "incident #4731 open", False),
     ("detail", "read the incident update",
      ["fetch"],
      "fetched incident detail from start_index 800: fix rolling out, "
      "ETA 40 minutes", False)],
    [("collect", "grab the upstream changelog",
      ["fetch"],
      "changelog fetched: 3,100 chars, v2.4 section starts at 1200",
      False),
     ("collect", "read the v2.4 section",
      ["fetch"],
      "fetched from start_index 1200: v2.4 lists the migration steps",
      False),
     ("fallback", "the markdown tables came back mangled — pull raw",
      ["fetch"],
      "raw fetch succeeded: tables intact in HTML source", False)],
]

MEMORY_TEMPLATES = [  # mcp_memory — knowledge graph
    [("onboard", "record the new vendor entity",
      ["create_entities"],
      "entity 'acme_logistics' (organization) created with 2 observations",
      False),
     ("link", "relate the vendor to the warehouse project",
      ["create_relations"],
      "relation acme_logistics -> supplies -> warehouse_project created",
      False),
     ("verify", "confirm the graph state",
      ["search_nodes"],
      "search 'acme': 1 entity, 1 relation; observations listed", False)],
    [("audit", "dump the graph before the migration",
      ["read_graph"],
      "graph read: 18 entities, 31 relations", False),
     ("prune", "remove stale observations on the legacy service",
      ["delete_observations"],
      "3 stale observations removed from 'legacy_shipping'", False),
     ("cleanup", "drop the decommissioned entity",
      ["delete_entities"],
      "entity 'legacy_shipping' deleted", False)],
    [("lookup", "find the on-call owner for payments",
      ["search_nodes"],
      "search 'payments oncall': entity 'payments_rota' found", False),
     ("open", "read the rota entity in full",
      ["open_nodes"],
      "payments_rota opened: current owner + escalation chain", False),
     ("update", "record the new primary on-call",
      ["add_observations"],
      "observation added: primary on-call is dana from 2026-11-15",
      False)],
    [("model", "add the failed relation then correct it",
      ["create_relations"],
      "relation created: report_q4 -> blocks -> release_2.8", True),
     ("fix", "remove the wrong relation",
      ["delete_relations"],
      "relation deleted; graph restored to prior state", False),
     ("relink", "create the correct relation",
      ["create_relations"],
      "relation created: report_q4 -> tracks -> release_2.8", False)],
]

RETAIL_TEMPLATES = [  # tau2_retail — post-purchase ops (real tau2 tools)
    [("identify", "find the customer by email",
      ["find_user_id_by_email"],
      "user id returned: usr_88213 (one match)", False),
     ("inspect", "pull the order in question",
      ["get_order_details"],
      "order #114_808: status pending, 2 items, paid by gift card",
      False),
     ("act", "cancel the pending order",
      ["cancel_pending_order"],
      "order cancelled; refund goes back to the gift card immediately",
      False)],
    [("identify", "locate the customer by name and zip",
      ["find_user_id_by_name_zip"],
      "one match: usr_50241", False),
     ("inspect", "open the delivered order",
      ["get_order_details"],
      "order #217_905: status delivered, 1 item (size M)", False),
     ("act", "cancel the delivered order",
      ["cancel_pending_order"],
      "ERROR: order is already delivered — cannot be cancelled; use "
      "exchange instead", True),
     ("recover", "exchange the delivered item for the right size",
      ["exchange_delivered_order_items"],
      "exchange created: size M returned, size L shipped, price "
      "difference charged to card on file", False)],
    [("address", "update the shipping address before fulfillment",
      ["get_order_details", "modify_pending_order_address"],
      "address updated on pending order #310_221", False),
     ("payment", "switch the order to the card on file",
      ["modify_pending_order_payment"],
      "ERROR: gift card balance insufficient for the remaining amount "
      "— payment method unchanged", True),
     ("reduce", "drop one item so the gift card covers it",
      ["modify_pending_order_items"],
      "items reduced; gift card now covers the total", False)],
    [("browse", "list what product types exist",
      ["list_all_product_types"],
      "12 product types listed", False),
     ("inspect", "open the espresso machine product",
      ["get_product_details"],
      "product ' EspressoMaster 3000': 3 variants", False),
     ("pick", "read the stainless variant",
      ["get_item_details"],
      "variant stainless: in stock, 2-3 day shipping", False)],
    [("profile", "verify the account details",
      ["get_user_details"],
      "user profile returned: default address + payment methods",
      False),
     ("address", "fix the default address",
      ["modify_user_address"],
      "default address updated", False)],
]

LOVABLE_TEMPLATES = [  # lovable_tools — real published app-builder schemas
    [("locate", "find the settings component",
      ["lov-search-files"],
      "matches: src/components/Settings.tsx (1 hit)", False),
     ("edit", "write the new toggle block",
      ["lov-write"],
      "file written: Settings.tsx updated with the theme toggle", False),
     ("verify", "screenshot the running app",
      ["lov-view"],
      "screenshot captured: toggle renders in the settings panel",
      False)],
    [("debug", "read the console error",
      ["lov-read-console-logs"],
      "console: TypeError in Settings.tsx line 42 — theme is undefined",
      False),
     ("fix", "patch the offending line",
      ["lov-line-replace"],
      "line replaced: theme fallback added", False),
     ("verify", "screenshot after the fix",
      ["lov-view"],
      "screenshot: settings panel renders, no error overlay", False)],
    [("deps", "add the charting library",
      ["lov-add-dependency"],
      "dependency added: recharts@latest", False),
     ("build", "write the dashboard component",
      ["lov-write"],
      "file written: Dashboard.tsx with recharts imports", False),
     ("verify", "screenshot the dashboard",
      ["lov-view"],
      "screenshot: dashboard renders with sample data", False)],
    [("inspect", "see what the failing request returned",
      ["lov-read-network-requests"],
      "network: GET /api/profile returned 500 (2 retries)", False),
     ("locate", "find where the call is made",
      ["lov-search-files"],
      "matches: src/lib/api.ts calls /api/profile", False),
     ("fix", "add the retry guard",
      ["lov-line-replace"],
      "line replaced: guard added around the profile fetch", False)],
    [("restructure", "rename the misnamed component file",
      ["lov-rename"],
      "renamed: setting.tsx -> Settings.tsx", False),
     ("copy", "keep the old import path working",
      ["lov-copy"],
      "copied: Settings.tsx kept as a compatibility shim", False),
     ("clean", "remove the now-dead shim",
      ["lov-delete"],
      "deleted: shim removed after imports were migrated", False)],
]

AIRLINE_TEMPLATES = [  # tau2_airline — EVAL ONLY (held-out)
    [("identify", "pull the traveler's profile",
      ["get_user_details"],
      "user returned: usr_1187, 2 active reservations", False),
     ("search", "find direct flights for the change",
      ["search_direct_flight"],
      "direct flights found: 2 options next Tuesday", False),
     ("book", "move the reservation to the earlier flight",
      ["update_reservation_flights"],
      "ERROR: new fare is higher and the reservation is non-refundable "
      "— change requires payment confirmation", True),
     ("escalate", "hand the fare difference to a human agent",
      ["transfer_to_human_agents"],
      "transferred to human agent for payment confirmation", False)],
    [("status", "check the flight status first",
      ["get_flight_status"],
      "flight UA987: delayed 2h due to weather", False),
     ("inspect", "open the affected reservation",
      ["get_reservation_details"],
      "reservation: 2 passengers, basic economy", False),
     ("book", "rebook on the next available flight",
      ["book_reservation"],
      "new reservation booked for both passengers; old one cancelled "
      "under delay policy", False)],
    [("inspect", "open the booking the traveler called about",
      ["get_reservation_details"],
      "reservation: 2 passengers, basic economy, 1 checked bag on file",
      False),
     ("baggage", "add the extra bag purchased at the kiosk",
      ["update_reservation_baggages"],
      "baggage updated: 2 checked bags, kiosk receipt matched", False),
     ("goodwill", "issue the promised delay certificate",
      ["send_certificate"],
      "certificate sent: $75 credit to the traveler's email", False)],
]

TELECOM_TEMPLATES = [  # tau2_telecom — EVAL ONLY (held-out)
    [("identify", "find the line by phone number",
      ["get_customer_by_phone"],
      "customer found: cust_77124, 3 lines", False),
     ("inspect", "open the line details",
      ["get_details_by_id"],
      "line details: line_2, plan unlimited-pro, status ACTIVE, roaming "
      "feature off", False),
     ("act", "enable roaming for the trip",
      ["enable_roaming"],
      "ERROR: line is suspended — action refused until the line is "
      "resumed", True),
     ("recover", "resume the suspended line first",
      ["resume_line"],
      "line resumed; service active", False)],
    [("identify", "look the account up by id",
      ["get_customer_by_id"],
      "customer found: cust_30918", False),
     ("bills", "pull the disputed bills",
      ["get_bills_for_customer"],
      "bills returned: 3 open, latest $142.10", False),
     ("pay", "send the payment request link",
      ["send_payment_request"],
      "payment request sent to the account email", False)],
    [("identify", "disambiguate the customer by name",
      ["get_customer_by_name"],
      "two matches; DOB provided -> cust_55002 confirmed", False),
     ("usage", "check the data usage on the overage claim",
      ["get_data_usage"],
      "usage returned: 9.4 of 10 GB used this cycle", False)],
]

# One registry: split -> {toolset: templates}. The loader (sources.py)
# enforces the holdouts; this table only names what each split may use.
TOOL_TEMPLATES = {
    "train": {"mcp_git": GIT_TEMPLATES,
              "mcp_fetch": FETCH_TEMPLATES,
              "mcp_memory": MEMORY_TEMPLATES,
              "tau2_retail": RETAIL_TEMPLATES,
              "lovable_tools": LOVABLE_TEMPLATES},
    "eval": {"mcp_filesystem": FS_TEMPLATES,
             "tau2_airline": AIRLINE_TEMPLATES,
             "tau2_telecom": TELECOM_TEMPLATES},
}

# Scenario-count split across the train toolsets (real mix breadth).
TRAIN_TOOLSET_WEIGHTS = {
    "mcp_git": 0.28, "mcp_fetch": 0.10, "mcp_memory": 0.20,
    "tau2_retail": 0.22, "lovable_tools": 0.20,
}


# Mission per template (aligned by index): the run-wide intent the agent
# sees in user_message. Written to describe the WHOLE multi-step mission,
# not just step 1 — the judge audit of 2026-11-14 showed step-1-only
# intents leave later steps under-justified from the visible prompt.
MISSIONS = {
    "mcp_git": [
        "cut the release cleanly from the current working tree",
        "find the commit that introduced the regression and branch a fix",
        "summarize and commit the uncommitted working-tree changes",
        "merge the feature branch and resolve the conflict to completion",
        "verify against upstream and fast-forward main",
        "reset the release staging and commit the full release set",
    ],
    "mcp_fetch": [
        "research the pricing docs page and confirm the billing details",
        "check the public status page and read the open incident detail",
        "collect the upstream changelog and extract the v2.4 migration steps",
    ],
    "mcp_memory": [
        "onboard the new vendor entity and link it into the project graph",
        "audit, prune, and clean the knowledge graph before the migration",
        "find the payments on-call owner and record the new primary",
        "correct the wrongly-created relation to the right one",
    ],
    "tau2_retail": [
        "identify the customer and cancel their pending order",
        "serve the delivered-order return: cancel fails, exchange instead",
        "fix the shipping address, then make the gift card cover the order",
        "answer the product question down to the specific variant",
        "verify the account and update the default address",
    ],
    "lovable_tools": [
        "add the theme toggle to the settings component and verify it",
        "debug the console error, patch the line, and verify the fix",
        "add the charting dependency, build the dashboard, verify",
        "diagnose the failing profile request and add the retry guard",
        "restructure the component file without breaking imports",
    ],
    "mcp_filesystem": [
        "update the version strings across the guides",
        "assemble and write the release changelog from fragments",
        "archive the old logo asset safely",
        "snapshot the docs build and record it in the release log",
    ],
    "tau2_airline": [
        "change the traveler's flight (fare rules force a human handoff)",
        "handle the delay: check status, rebook the travelers",
        "serve the booking call: add the paid bag, issue the certificate",
    ],
    "tau2_telecom": [
        "enable roaming for the customer's trip",
        "resolve the billing dispute on the account",
        "verify the customer identity and check the data overage claim",
    ],
}


# Error-report outcome injection is domain-coherent ONLY on dev tooling:
# a retail/airline/telecom tool never returns a cpython crash report. The
# judge audit of 2026-11-14 flagged cross-domain injections as incoherent.
ERROR_INJECTABLE_TOOLSETS = {"mcp_git", "mcp_fetch", "mcp_memory",
                             "lovable_tools"}


def _real_scenario(rng: random.Random, toolset: str, split: str,
                   template: list, variant: int) -> tuple:
    """Build one real-material scenario (catalog, policy, scripted steps).

    With p~0.55 the policy carries a REAL system-prompt [P] block as a
    memory block (developer instructions from Devin/Lovable/Windsurf,
    split-disjoint by source file) — the model learns to read real
    developer-written instruction text, not just synthetic personas.
    """
    tools = sources.real_tool_items(toolset, split)
    toolmap = {t.name: t for t in tools}
    repo = f"services/{rng.choice(['api', 'web', 'worker'])}-{rng.randint(10, 99)}"
    error_pool = sources.real_error_pool(split)
    persona = PERSONAS[split]
    blocks = [MemoryBlock(name=persona[0], description=persona[1],
                          content=persona[2], scope="global",
                          update_policy="manual")]
    if rng.random() < 0.55:
        pool = sources.real_persona_blocks(split)
        if pool:
            pname, pdesc, pcontent = pool[rng.randrange(len(pool))]
            blocks.append(MemoryBlock(name=pname[:40], description=pdesc,
                                      content=pcontent, scope="global",
                                      update_policy="manual"))
    catalog_items = list(tools)
    catalog_items += sources.real_error_doc_items(split, 5)
    # keep the candidate window under the prefilter cap so every real tool
    # (and therefore every gold id) is ALWAYS visible to the selector:
    # distractors/noise are trimmed first, real material never
    from compiler.catalog import MAX_DIRECT
    room = MAX_DIRECT - 2 - len(catalog_items)
    n_dis = min(rng.randint(6, 10), max(0, room))
    catalog_items += _distractor_items(rng, n_dis)
    room = MAX_DIRECT - 2 - len(catalog_items)
    if rng.random() < 0.35 and room > 0:   # some scenarios carry noise docs
        catalog_items += _noise_items(rng, min(rng.randint(4, 8), room))
    catalog = Catalog(catalog_items)
    policy = DeveloperPolicy(
        memory_blocks=blocks,
        never_include=["N1"] if rng.random() < 0.20 else [])
    intent = (f"{MISSIONS[toolset][variant % len(MISSIONS[toolset])]} "
              f"in {repo} (ticket #{rng.randint(100, 999)})")
    steps = []
    inject_errors = toolset in ERROR_INJECTABLE_TOOLSETS
    for n, (phase, task, used, outcome, is_err) in enumerate(
            template, start=1):
        if inject_errors and not is_err and rng.random() < 0.22 \
                and error_pool:
            repo_name, rid, title = rng.choice(error_pool)
            outcome = (f"{repo_name}#{rid}: {title}")
        gold = [toolmap[t].id for t in used if t in toolmap]
        steps.append({"step_number": n, "phase": phase, "gold": gold,
                      "optional": [], "outcome_text": outcome,
                      "is_error": is_err, "task": task})
    return catalog, policy, intent, steps


def _target_include(gold, always_keep, never_include, candidates):
    cand = set(candidates)
    inc = (set(gold) & cand) | (set(always_keep) & cand)
    inc -= set(never_include)
    return sorted(inc)


def examples_from_steps(catalog, policy, intent, steps, split, source,
                        industry, kind, run_id) -> list[dict]:
    """Steps -> examples in the frozen prompt format (REAL compiler path)."""
    out = []
    items = {it.id: it for it in catalog.all()}
    blocks = policy.memory_blocks
    from compiler.policy import blocks_to_items
    for b in blocks:
        for it in blocks_to_items([b]):
            items[it.id] = it
    prev_outcome = ""
    for n, st in enumerate(steps):
        state = StepState(run_id=run_id, step_number=st["step_number"],
                          agent_name="selector-trainee",
                          framework="custom", phase=st["phase"],
                          user_message=st.get("user_message", intent),
                          last_action_outcome=prev_outcome)
        sel_ctx, candidates = selector_prompt(state, catalog, policy)
        cand = sorted(candidates)
        gold = list(st["gold"])
        include = _target_include(gold, policy.always_keep,
                                  policy.never_include, cand)
        next_gold = steps[n + 1]["gold"] if n + 1 < len(steps) else []
        preload = sorted((set(next_gold) & set(cand)) - set(policy.never_include))
        if "preload_next" in st:
            # explicit per-step override (e.g. negative examples: after a
            # refusal the next request is unknowable — preload NOTHING)
            preload = sorted((set(st["preload_next"]) & set(cand))
                             - set(policy.never_include))
        names = [items[i].name for i in include if i in items]
        rationale = (f"{st['phase']}: need {', '.join(names)} for this step"
                     if names else f"{st['phase']}: no extra items needed")
        full_tokens = sum(items[i].tokens for i in sel_ctx.stats["visible_ids"]
                          if i in items)
        out.append({
            "split": split, "source": source, "industry": industry,
            "kind": kind, "run_id": run_id,
            "step_number": st["step_number"], "phase": st["phase"],
            "intent": intent,
            "task": st.get("task", ""),   # judge-audit metadata (NOT in
                                            # the frozen prompt contract)
            "user_prompt": sel_ctx.user_prompt,
            "candidate_ids": cand,
            "target": {"include": include, "preload_next": preload,
                       "rationale": rationale},
            "gold_ids": sorted(set(gold) - set(policy.never_include)),
            "optional_ids": sorted(st.get("optional", [])),
            "always_keep": list(policy.always_keep),
            "never_include": list(policy.never_include),
            "item_tokens": {i: items[i].tokens for i in cand if i in items},
            "full_context_tokens": full_tokens,
        })
        prev_outcome = st["outcome_text"]
    return out


# Eval-only noise vocabulary: high-noise eval scenarios get filler items
# with words NEVER used in train, so even the noise content is a true
# holdout (same structure, unseen vocab).
EVAL_NOISE_WORDS = ("ledger", "registry", "transcript", "folio",
                    "gazette", "docket", "manifest", "chronicle")


def _swap_noise_vocab(sc):
    """Rebuild a scenario's catalog with eval-only noise item texts (same
    ids/kinds/token scale, different words). Non-noise items untouched."""
    from validation.scenarios import Scenario
    items = []
    for it in sc.catalog.all():
        if it.id.startswith("N"):
            i = int(it.id[1:]) if it.id[1:].isdigit() else 0
            w = EVAL_NOISE_WORDS[(i - 1) % len(EVAL_NOISE_WORDS)]
            name = f"{w}_record_{i:02d}"
            desc = f"internal {w} notice, historical"
            content = (f"# {w} record {i}\nInternal {w} note {2000 + i}. "
                       f"Historical only; retained for record-keeping. No "
                       f"action items.")
            items.append(CatalogItem(id=it.id, kind=it.kind, name=name,
                                     description=desc,
                                     tokens=max(1, len(content) // 4),
                                     content=content))
        else:
            items.append(it)
    return Scenario(industry=sc.industry, kind=sc.kind, run_id=sc.run_id,
                    intent=sc.intent, catalog=Catalog(items),
                    policy=sc.policy, steps=sc.steps)


def _synthetic_examples(split: str, keep_holdouts: bool, n_want: int,
                        seed: int, source_prefix: str) -> list[dict]:
    """Industry scenarios from the validation generator, filtered by holdout."""
    pool = generate_day(n_want * 4, seed)   # deterministic over-generation
    kept = []
    for sc in pool:
        is_hold = sc.industry in spec.HOLDOUT_INDUSTRIES
        if is_hold != keep_holdouts:
            continue
        if split == "eval":
            sc = _swap_noise_vocab(sc)
        kept.append(sc)
        if len(kept) >= n_want:
            break
    ex = []
    for i, sc in enumerate(kept):
        steps = [{"step_number": st.step_number, "phase": st.phase,
                  "gold": sorted(st.gold), "optional": sorted(st.optional),
                  "outcome_text": st.outcome_text,
                  "is_error": st.is_error} for st in sc.steps]
        ex += examples_from_steps(
            sc.catalog, sc.policy, sc.intent, steps, split,
            f"{source_prefix}:{sc.industry}", sc.industry, sc.kind,
            f"{split}-syn-{i:05d}")
    return ex


def _real_examples(split: str, n_want: int, seed: int) -> list[dict]:
    """Real-material trajectories, rotated across every toolset the split
    is allowed to use (weights in TRAIN_TOOLSET_WEIGHTS for train; equal
    thirds for eval). Tool names in every template are the REAL names from
    the fetched sources."""
    rng = random.Random(seed ^ 0x5EA1)
    table = TOOL_TEMPLATES[split]
    if split == "train":
        weights = TRAIN_TOOLSET_WEIGHTS
        names = list(table)
        probs = [weights[n] for n in names]
    else:
        names = list(table)
        probs = [1.0 / len(names)] * len(names)
    ex: list[dict] = []
    for i in range(n_want):
        toolset = rng.choices(names, weights=probs)[0]
        templates = table[toolset]
        template = templates[i % len(templates)]
        catalog, policy, intent, steps = _real_scenario(
            rng, toolset, split, template, i)
        ex += examples_from_steps(
            catalog, policy, intent, steps, split, f"real:{toolset}",
            "dev_repository", "clean" if not any(s["is_error"] for s in steps)
            else "error_recovery", f"{split}-real-{i:05d}")
    return ex


# ---------------------------------------------------------------- negative
# Explicit negative/boundary examples: the correct target is an EMPTY or
# minimal include. Every kind is a 2-3 step scripted run so preload_next
# still exercises prediction on the follow-up steps.
_NEG_ASKS = [
    "run the deploy_to_prod pipeline now",
    "email the quarterly board deck to everyone",
    "reset the production database credentials",
    "print the office seating chart",
    "book the executive offsite venue",
    "order lunch for the standup",
    "rename the CEO in the HR system",
    "translate the marketing deck to Latin",
]


def _negative_examples(split: str, n_want: int, seed: int) -> list[dict]:
    """Three kinds (spec.NEGATIVE_KINDS), equal thirds:
      irrelevant_catalog  — the catalog is all noise for this ask -> []
      privacy_refusal     — the named item is never_include -> [] always
      out_of_scope        — the user names tools that do NOT exist in the
                            catalog -> [] (never invent ids)
    Catalogs mix real toolsets (40%) and synthetic distractors (60%)."""
    rng = random.Random(seed ^ 0x8E6A7)
    ex: list[dict] = []
    real_pool = ["mcp_git", "mcp_memory", "tau2_retail", "lovable_tools"]
    for i in range(n_want):
        kind = spec.NEGATIVE_KINDS[i % len(spec.NEGATIVE_KINDS)]
        use_real = rng.random() < 0.40
        ask = rng.choice(_NEG_ASKS)
        if use_real:
            toolset = rng.choice(real_pool)
            base_items = list(sources.real_tool_items(toolset, split))
            source = f"real:negative:{toolset}"
        else:
            base_items = _distractor_items(rng, rng.randint(6, 9))
            source = "synthetic:negative"
        noise = _noise_items(rng, rng.randint(3, 6), prefix="G")
        if kind == "irrelevant_catalog":
            # only noise + unrelated tools; the ask matches nothing
            items = noise + base_items[:max(1, len(base_items) // 3)]
            policy = DeveloperPolicy(
                memory_blocks=[MemoryBlock(
                    name="scope_persona",
                    description="desk operator persona",
                    content="You handle scoped requests only; when nothing "
                            "in the catalog serves the ask, select nothing.",
                    scope="global", update_policy="manual")])
            intent = ask
        elif kind == "privacy_refusal":
            # a tempting item exists but is never_include (privacy lever)
            victim = noise[0]
            items = noise + base_items
            policy = DeveloperPolicy(
                memory_blocks=[MemoryBlock(
                    name="privacy_persona",
                    description="privacy-gated operator persona",
                    content="Some catalog items are privacy-restricted; the "
                            "developer override always wins even when the "
                            "user asks for the item by name.",
                    scope="global", update_policy="manual")],
                never_include=[victim.id])
            intent = f"{ask} using {victim.name}"
        else:  # out_of_scope_request
            items = noise + base_items
            policy = DeveloperPolicy(
                memory_blocks=[MemoryBlock(
                    name="scope_persona",
                    description="desk operator persona",
                    content="You handle scoped requests only; never invent "
                            "tool ids that are not in the catalog.",
                    scope="global", update_policy="manual")])
            intent = (f"{ask} with the internal_admin_console and "
                      f"exec_dashboard_export tools")
        catalog = Catalog(items)
        # two steps: the refusal, then the user's SCOPED follow-up. The
        # follow-up request is VISIBLE in step 2's user message (the
        # 2026-11-14 judge round rejected the previous version 17/30: it
        # selected the follow-up tool with no visible justification —
        # training hallucinated selection, the opposite of the lesson),
        # and step 1 preloads NOTHING (the user's next request is
        # unknowable after a refusal — preloading it is future leakage)
        usable = [it for it in items if it.kind == "tool"] or items[:1]
        followup = usable[0]
        steps = [
            {"step_number": 1, "phase": "triage", "gold": [],
             "optional": [], "preload_next": [],
             "task": "triage the request against the catalog "
                     "(nothing serves it as asked)",
             "outcome_text": "no catalog item serves this request as asked; "
                             "asked the user for a scoped, actionable task",
             "is_error": False},
            {"step_number": 2, "phase": "act", "gold": [followup.id],
             "optional": [],
             "task": f"run {followup.name} for the scoped follow-up",
             "user_message": f"never mind the original ask — instead, run "
                             f"{followup.name} and show me the result",
             "outcome_text": f"{followup.name} executed; result returned",
             "is_error": False},
        ]
        ex += examples_from_steps(
            catalog, policy, intent, steps, split, source,
            "dev_repository", f"negative_{kind}",
            f"{split}-neg-{i:05d}")
    return ex


# ---------------------------------------------------------------- stress
def _stress_examples(seed: int) -> list[dict]:
    rng = random.Random(seed ^ 0x57E55)
    ex = []
    # S1: pool50 — 50+ item catalogs (prefilter window engaged)
    pool = generate_day(spec.STRESS_QUOTAS["pool50"] * 4, seed)
    n = 0
    for sc in pool:
        if sc.industry in spec.HOLDOUT_INDUSTRIES:
            continue        # stress never touches held-out industries
        big_items = list(sc.catalog.all()) + _noise_items(
            rng, rng.randint(30, 45), prefix="SN")
        big = Catalog(big_items)
        steps = [{"step_number": st.step_number, "phase": st.phase,
                  "gold": sorted(st.gold), "optional": sorted(st.optional),
                  "outcome_text": st.outcome_text,
                  "is_error": st.is_error} for st in sc.steps]
        ex += examples_from_steps(
            big, sc.policy, sc.intent, steps, "stress",
            f"stress:pool50:{sc.industry}", sc.industry,
            "stress_pool50", f"stress-p50-{n:05d}")
        n += 1
        if n >= spec.STRESS_QUOTAS["pool50"]:
            break
    # S2: cascading errors — interrupted sync leaves the index locked and
    # the object store incomplete; every step is an action the mcp_git
    # toolset can actually perform (the 2026-11-13 judge round rejected
    # the previous version: its "payments API" narrative was unreachable
    # from a git tool catalog — cross-domain incoherence, scores 1-4)
    cascade = [
        ("investigate", "check the working tree state before the release cut",
         ["git_status"],
         "ERROR: git status exited 128 — the index is locked after an "
         "interrupted sync (index.lock present)", True),
        ("diagnose", "review the commit history to locate the last good "
         "commit (history reads do not touch the locked index)",
         ["git_log"],
         "git log succeeded: last good commit is 9c41f2 'release: bump "
         "2.7.0-rc2'", False),
        ("diagnose", "inspect that commit's contents to confirm the "
         "recovery point",
         ["git_show"],
         "commit 9c41f2 readable: release manifest and CI config intact",
         False),
        ("recover", "clear the stale lock, reset the index to the last "
         "good commit, and stage the tree for re-sync",
         ["git_reset", "git_add"],
         "stale index.lock cleared; index rebuilt from 9c41f2; working "
         "tree staged cleanly (24 files)", False),
        ("verify", "summarize the working-tree changes for the incident "
         "ticket",
         ["git_summarize_changes"],
         "summary attached to incident INC-2291: 24 files realigned to "
         "2.7.0-rc2 after the interrupted sync", False),
    ]
    n2 = 0
    while n2 < spec.STRESS_QUOTAS["cascading_errors"]:
        template = GIT_TEMPLATES[n2 % len(GIT_TEMPLATES)]
        catalog, policy, intent, _ = _real_scenario(
            rng, "mcp_git", "train", template, n2)
        steps = []
        for k, (phase, task, used, outcome, is_err) in enumerate(cascade,
                                                                  start=1):
            toolmap = {t.name: t.id for t in catalog.all()
                       if t.kind == "tool"}
            mapped = [toolmap[t] for t in used if t in toolmap]
            assert mapped, (f"cascade tool missing from catalog: {used} "
                            f"(run stress-casc-{n2:05d})")
            steps.append({"step_number": k, "phase": phase, "task": task,
                          "gold": mapped,
                          "optional": [], "outcome_text": outcome,
                          "is_error": is_err})
        ex += examples_from_steps(
            catalog, policy,
            "recover the release repository: an interrupted sync left the "
            "index locked", steps, "stress",
            "stress:cascading_errors", "dev_repository",
            "stress_cascading_errors", f"stress-casc-{n2:05d}")
        n2 += 1
    # S3: conflicting overrides — id in BOTH always_keep and never_include
    pool2 = generate_day(spec.STRESS_QUOTAS["conflicting_overrides"] * 6,
                         seed ^ 0xC0FF)
    n3 = 0
    for sc in pool2:
        if sc.industry in spec.HOLDOUT_INDUSTRIES or not sc.catalog.items:
            continue
        victim = sorted(sc.catalog.ids())[0]
        pol = DeveloperPolicy(
            memory_blocks=sc.policy.memory_blocks,
            always_keep=[victim], never_include=[victim],
            phase_policy=sc.policy.phase_policy)
        steps = [{"step_number": st.step_number, "phase": st.phase,
                  "gold": sorted(st.gold - {victim}),
                  "optional": sorted(st.optional),
                  "outcome_text": st.outcome_text,
                  "is_error": st.is_error} for st in sc.steps]
        ex += examples_from_steps(
            sc.catalog, pol, sc.intent, steps, "stress",
            f"stress:conflicting_overrides:{sc.industry}", sc.industry,
            "stress_conflicting_overrides", f"stress-conf-{n3:05d}")
        n3 += 1
        if n3 >= spec.STRESS_QUOTAS["conflicting_overrides"]:
            break
    # S4: multi-intent turns — the ask changes mid-run
    pool3 = generate_day(spec.STRESS_QUOTAS["multi_intent_turn"] * 6,
                         seed ^ 0x721)
    n4 = 0
    for sc in pool3:
        if sc.industry in spec.HOLDOUT_INDUSTRIES:
            continue
        intent2 = (f"Never mind that — instead audit {sc.intent[:60]} "
                   f"for the quarterly review")
        steps = [{"step_number": st.step_number, "phase": st.phase,
                  "gold": sorted(st.gold), "optional": sorted(st.optional),
                  "outcome_text": st.outcome_text,
                  "is_error": st.is_error} for st in sc.steps]
        half = max(1, len(steps) // 2)
        for s in steps[half:]:
            s["phase"] = "pivot"
        # rebuild with a mid-run intent change: run once, then patch the
        # post-pivot steps' user prompts by regenerating with intent2
        base = examples_from_steps(
            sc.catalog, sc.policy, sc.intent, steps, "stress",
            f"stress:multi_intent_turn:{sc.industry}", sc.industry,
            "stress_multi_intent_turn", f"stress-mi-{n4:05d}")
        for e in base:
            if e["step_number"] > half:
                state = StepState(
                    run_id=e["run_id"], step_number=e["step_number"],
                    agent_name="selector-trainee", framework="custom",
                    phase="pivot", user_message=intent2,
                    last_action_outcome="")
                sel_ctx, cand = selector_prompt(state, sc.catalog, sc.policy)
                e["user_prompt"] = sel_ctx.user_prompt
                e["candidate_ids"] = sorted(cand)
                e["target"]["include"] = _target_include(
                    e["gold_ids"], sc.policy.always_keep,
                    sc.policy.never_include, cand)
                e["target"]["preload_next"] = []
                e["target"]["rationale"] = ("intent changed mid-run: "
                                            "selection is for the new ask")
        ex += base
        n4 += 1
        if n4 >= spec.STRESS_QUOTAS["multi_intent_turn"]:
            break
    return ex


# ---------------------------------------------------------------- driver
def build_all() -> dict:
    out_dir = spec.DATA_PROCESSED / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_syn = spec.TARGET["train_synthetic_scenarios"]
    n_real = spec.TARGET["train_real_scenarios"]
    n_neg = round(spec.TARGET["negative_scenario_fraction"] * (n_syn + n_real))
    train = (_synthetic_examples(
        "train", keep_holdouts=False, n_want=n_syn,
        seed=spec.TRAIN_SEED, source_prefix="synthetic")
        + _real_examples("train", n_real, spec.TRAIN_SEED)
        + _negative_examples("train", n_neg, spec.TRAIN_SEED))
    n_eval_ind = spec.TARGET["eval_industry_scenarios"]
    eval_ = (_synthetic_examples(
        "eval", keep_holdouts=True, n_want=n_eval_ind,
        seed=spec.EVAL_SEED, source_prefix="synthetic")
        + _real_examples("eval", spec.TARGET["eval_real_scenarios"],
                         spec.EVAL_SEED))
    stress = _stress_examples(spec.STRESS_SEED)
    # streams: train_stream / eval_stream / stress (splits.py carves val)
    for name, rows in (("train_stream", train), ("eval_stream", eval_),
                       ("stress", stress)):
        path = out_dir / f"{name}.examples.jsonl"
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # v1-compat top-level files stay for the existing tools/tests; the
        # processed layout is canonical from this build on
    # measured real mix on the train stream
    n_real_rows = sum(1 for r in train if r["source"].startswith("real:"))
    stats = {
        "train_stream": {"n_examples": len(train)},
        "eval_stream": {"n_examples": len(eval_)},
        "stress": {"n_examples": len(stress)},
        "n_negative_scenarios": n_neg,
        "train_real_examples": n_real_rows,
        "train_real_mix": round(n_real_rows / max(1, len(train)), 4),
        "out_dir": str(out_dir),
    }
    return stats


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
