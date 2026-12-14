"""Fixed Qwen4 MoE hosted wire-tool-free prompt recipe.

Planning only uses public first-party bytes and the pinned native tokenizer.
No generator, credential, network, or model output participates in planning.
The generic bodies must keep insertion order: sealed hosted wire hashes include it.
"""
from __future__ import annotations

import copy
import json
import importlib.util
from pathlib import Path
import re
import sys

from fidelity_generation import token_ids
from fidelity_windows import MAX_TOKENS, bucket, canonical

from . import hosted_text as ht, sources

DEVIATION_ID = "hosted-wire-tool-free-ad/1"
VERSION_SUFFIX = "-hosted-wire-tool-free-ad-1"
ROOT = Path(__file__).resolve().parents[4]
# Freeze the original source ordering for this distinct recipe. C continues to
# use the original list in fidelity-set.py; only hosted B/E and its padding
# corpus use the deterministic whole-file public-wire admission below.
ORIGINAL_REPO_FILES = (
    "rust/crates/cuteafd-api/src/openai/probe.rs", "scripts/bench/bench-agentic-session.py",
    "python/reference/families/deepseek_v41/golden.py", "rust/crates/cuteafd-bench/src/client.rs",
    "scripts/bench/make-fidelity-reference.py", "rust/crates/cuteafd-bench/src/reference.rs",
    "rust/crates/cuteafd-bench/src/panels/agentic.rs", "rust/crates/cuteafd-bench/src/panels/quality.rs",
    "rust/crates/cuteafd-daemon-shared/src/shared/probe.rs", "native/shared/cuda/norm.cu",
)
PLAN_SCHEMA = "cuteafd.qwen4_moe.wire-tool-free-precommit/1"
CASE_IDS = tuple(f"{block}{i:02d}" for block, count in (("a", 26), ("b", 12), ("d", 6), ("e", 9))
                 for i in range(count))
# This is a route preview, not a policy, approval or credential. The real /5
# policy is independently sealed only after these exact drafts are hashed.
ROUTE_PREVIEW = {"schema": "cuteafd.qwen4_moe.hosted-policy/5",
                 "model_id": "qwen/qwen4-35b-a3b", "provider_slug": "alibaba",
                 "reasoning": {"effort": "high"}}

A_SYS=("You are a careful software engineer reviewing the supplied public fixture repository. "
       "No tools, external state or execution are available. Use only the supplied tree and source excerpts. "
       "Identify the root cause or requested invariant; propose a precise minimal patch and focused regression tests, "
       "including test commands and expected behavior. Do not claim execution or changes actually performed. "
       "Give your analysis and proposed patch or tests in the visible answer.")
D_SYS=("Produce a complete visible JSON object in the final answer, with fields requested by the task. "
       "No tools or execution are available. In-prompt tool schemas are data only, not callable APIs. "
       "Do not emit actual tool-call envelopes or use markdown fences.")

def public_source_inventory(root=ROOT):
    # The original corpus contains files rejected by public-wire admission.
    # Select whole public-guard-passing files once, before any response:
    # never scrub, inspect matches, or retain a "safe" substring of a RED file.
    # C still uses the original local corpus in fidelity-set.py.
    public_files, source_selection = [], []
    for path in ORIGINAL_REPO_FILES:
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root.resolve()) or path.startswith("third_party/"):
            raise ValueError("wire-free source path is not first-party")
        text = f"File: {path}\n{resolved.read_text()}"
        try:
            ht.public_wire({"messages": [{"role": "user", "content": text}]})
        except ValueError:
            source_selection.append({"path": path, "admitted": False})
        else:
            public_files.append(path)
            source_selection.append({"path": path, "admitted": True, "sha256": ht.sha(resolved.read_bytes())})
    if len(public_files) < 5:
        raise ValueError("wire-free B/E public source inventory is too small")
    corpus = "\n\n".join(f"File: {path}\n{(root / path).read_text()}" for path in public_files)
    ht.public_wire({"messages": [{"role": "user", "content": corpus}]})
    return public_files, source_selection, corpus


def tool_schemas():
    """Load the repository-pinned public schema without running its executor."""
    _, _, adapter = ht.fixture_inventory()
    spec = importlib.util.spec_from_file_location("wire_free_agentic_schema", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TOOL_SCHEMAS


def padding_tail(renderer, request, message, prefix, padding, *, root=ROOT):
    """Exact standard-v2 trailing context, always labelled ctx.

    The request is the already verified wire object; message is reconstructed
    from the receipt. Return only the unscored-as-gen suffix and its route.
    Never remove or project any assistant tokens from the receipt prefix.
    """
    if type(padding) is not int or not 1 <= padding <= 512:
        raise ValueError("invalid wire-free context padding")
    _, _, corpus = public_source_inventory(root)
    assistant = {"role": "assistant", "content": message.get("content") or "",
                 "reasoning_content": message.get("reasoning_content") or ""}
    if message.get("tool_calls"):
        raise ValueError("wire-free padding cannot render a tool turn")
    text = corpus[:max(4096, padding * 8)]
    rendered = renderer.conversation_ids(request, request["messages"] + [assistant, {"role": "user", "content": text}])
    if rendered[:len(prefix)] == prefix:
        tail = rendered[len(prefix):len(prefix) + padding]
        kind = "native user turn"
    else:
        tail = token_ids(renderer.tokenizer, corpus)[:padding]
        kind = "raw repository text (renderer rewrites the scored turn)"
    if len(tail) != padding:
        raise ValueError("wire-free trailing context is shorter than required padding")
    return tail, kind


def prepare(renderer, native_identity, agentic, repo_files, root, added_tasks, structured, math_prompts):
    """Return one immutable plan for all 53 scheduled assistant requests.

    The returned manifest is the public receipt-binding surface. Bodies and
    geometry diagnostics are the separate local precommit artifact, not model
    data. A/D reproduce the sealed CPU geometry recipe (job #10802), whereas B/E
    preserve the original v2 one-turn source/target/size rules.
    """
    if tuple(repo_files) != ORIGINAL_REPO_FILES:
        raise ValueError("wire-free recipe requires exact original source list")
    fixture, files, _ = ht.fixture_inventory()
    if files != agentic.load_repo():
        raise ValueError("wire-free public fixture inventory differs")

    def full(path):
        return path, 1, len(files[path].splitlines(keepends=True))

    def part(path, first, last):
        if not 1 <= first <= last <= len(files[path].splitlines(keepends=True)):
            raise ValueError("wire-free fixture excerpt range differs")
        return path, first, last

    def excerpt(item):
        path, first, last = item
        raw = "".join(files[path].splitlines(keepends=True)[first - 1:last])
        return f"\n--- {path} (lines {first}-{last}) ---\n" + raw

    def meta(item):
        path, first, last = item
        return {"path": path, "file_sha256": ht.sha(files[path].encode()),
                "first_line": first, "last_line": last,
                "included_text_sha256": ht.sha(excerpt(item).encode())}

    def path_order(paths):
        return [full(x) for x in paths]

    docs = ["README.md", "CONTRIBUTING.md", "docs/architecture.md", "docs/importers.md", "CHANGELOG.md", "pyproject.toml"]
    support = [p for p in sorted(files) if p != "data/export-2024.csv" and p not in docs]
    # Exact reviewed A tasks, excerpts and semantic priority order. Whole-file
    # additions come only from the pinned public fixture. Never truncate a
    # prompt to fit a target and never choose a task using actual output.
    TASKS=[
     (agentic.TASKS[0]["prompt"],[part("ledger/money.py",15,45),part("ledger/money.py",87,109),part("tests/test_money.py",1,3),part("tests/test_money.py",27,41)],["docs/architecture.md","README.md"]),
     (agentic.TASKS[1]["prompt"],[part("ledger/parser.py",56,64),part("ledger/parser.py",74,107),part("tests/test_parser.py",1,11),part("tests/test_parser.py",32,42),part("data/export-2024.csv",1,3)],["docs/importers.md"]),
     (agentic.TASKS[2]["prompt"],[part("ledger/rates.py",42,79),part("tests/test_rates.py",1,11),part("tests/test_rates.py",25,38)],["docs/architecture.md"]),
     (agentic.TASKS[3]["prompt"],[part("ledger/dates.py",1,25),part("tests/test_dates.py",1,3),part("tests/test_dates.py",17,20),part("tests/test_report.py",1,16),part("tests/test_report.py",24,28),part("ledger/report.py",25,45)],["docs/architecture.md"]),
     (added_tasks[0],[part("ledger/money.py",15,45),part("ledger/money.py",87,109),part("tests/test_money.py",1,3),part("tests/test_money.py",27,41)],["docs/architecture.md","README.md"]),
     (added_tasks[1],[part("ledger/parser.py",56,64),part("ledger/parser.py",74,107),part("tests/test_parser.py",1,11),part("tests/test_parser.py",32,42)],["docs/importers.md","README.md"]),
     (added_tasks[2],[part("ledger/rates.py",42,79),part("tests/test_rates.py",1,11),part("tests/test_rates.py",25,38)],["docs/architecture.md","ledger/util/cache.py"]),
     (added_tasks[3],[full("ledger/dates.py"),full("tests/test_dates.py")],["ledger/report.py","tests/test_report.py","docs/architecture.md"]),
     (added_tasks[4],path_order(["ledger/money.py","ledger/report.py","ledger/journal.py","tests/test_money.py","tests/test_report.py"]),["ledger/dates.py","ledger/accounts.py","tests/test_journal.py"]),
     (added_tasks[5],path_order(["ledger/parser.py","ledger/importers/bank.py","ledger/importers/card.py","ledger/importers/paypal.py","tests/test_parser.py"]),["data/export-2024.csv","ledger/money.py","docs/importers.md"]),
     ("Review the envelope budget month rollover and non-rollover behavior; propose a focused correction or regression test for month-boundary spending.",path_order(["ledger/budget.py","ledger/report.py","ledger/journal.py","tests/test_budget.py","tests/test_report.py"]),["ledger/money.py","ledger/dates.py","tests/test_dates.py"]),
     ("Audit account chart names and posting account behavior; add a regression for a nested account boundary without changing existing account semantics.",path_order(["ledger/accounts.py","ledger/journal.py","tests/test_accounts.py","tests/test_journal.py"]),["ledger/report.py","ledger/money.py"]),
     ("Trace how journal balancing and monthly grouping interact; propose a minimal improvement and tests for balanced entries crossing a reporting boundary.",path_order(["ledger/journal.py","ledger/report.py","ledger/dates.py","tests/test_journal.py","tests/test_report.py"]),["ledger/accounts.py","ledger/money.py"]),
     ("Review rule matching order and precedence; propose a focused regression for overlapping rules and preserve existing rule semantics.",path_order(["ledger/rules.py","tests/test_rules.py","ledger/parser.py","ledger/journal.py"]),["ledger/tags.py","ledger/accounts.py","tests/test_parser.py"]),
     ("Review tag extraction, stripping, renaming and histogram behavior; add tests for repeated tags and report integration.",path_order(["ledger/tags.py","tests/test_tags.py","ledger/report.py","ledger/journal.py"]),["ledger/rules.py","tests/test_rules.py","ledger/parser.py"]),
     ("Audit the cache helper and rate-cache boundary contracts; propose targeted regression tests for repeated lookup and invalidation.",path_order(["ledger/util/cache.py","tests/test_util.py","ledger/rates.py","tests/test_rates.py"]),["ledger/money.py","ledger/util/config.py"]),
     ("Review forecast recurrence and month aggregation; propose a test for clamped month transitions and explain report implications.",path_order(["ledger/forecast.py","ledger/dates.py","ledger/report.py","tests/test_dates.py","tests/test_report.py"]),["ledger/money.py","ledger/budget.py"]),
     ("Review tax calculation and monetary rounding consistency; add precise tests for basis-point extraction and rounding boundaries.",path_order(["ledger/taxes.py","ledger/money.py","tests/test_money.py","ledger/report.py"]),["ledger/journal.py","ledger/budget.py","tests/test_report.py"]),
     ("Review deterministic reconciliation tie-breaking and one-to-one matches; propose tests for equal-date and equal-amount imported transactions.",path_order(["ledger/reconcile.py","ledger/parser.py","ledger/journal.py","tests/test_journal.py","tests/test_parser.py"]),["ledger/accounts.py","ledger/money.py"]),
     ("Review quoting and report formatting across CSV and HTML exporters; propose a minimal regression covering quoted descriptions and special text.",path_order(["ledger/export/csv_export.py","ledger/export/html_export.py","ledger/parser.py","ledger/report.py","tests/test_parser.py","tests/test_report.py"]),["ledger/money.py","ledger/journal.py"]),
     ("Trace negative half-cent rounding through the ledger, monthly report, and budget; explain the regression and propose a small fix plus comprehensive tests.",path_order(["ledger/money.py","ledger/journal.py","ledger/report.py","ledger/budget.py","ledger/accounts.py","tests/test_money.py","tests/test_report.py","tests/test_budget.py"]),["ledger/taxes.py","ledger/forecast.py","ledger/dates.py","tests/test_journal.py"]),
     ("Trace quoted CSV descriptions end-to-end across parser, importers, journal, reconciliation, and exports; propose the smallest compatible patch and tests.",path_order(["ledger/parser.py","ledger/importers/bank.py","ledger/importers/card.py","ledger/importers/paypal.py","ledger/journal.py","ledger/reconcile.py","ledger/export/csv_export.py","tests/test_parser.py","data/export-2024.csv"]),["ledger/money.py","ledger/accounts.py","ledger/report.py"]),
     ("Trace exchange-rate expiration and currency rounding through forecasting and reporting; propose boundary regression coverage and a minimal patch if warranted.",path_order(["ledger/rates.py","ledger/money.py","ledger/report.py","ledger/forecast.py","ledger/dates.py","tests/test_rates.py","tests/test_money.py","tests/test_report.py"]),["ledger/taxes.py","ledger/budget.py","ledger/journal.py","ledger/util/cache.py"]),
     ("Trace December and leap-year boundaries from import dates through journal and monthly report; propose a narrowly scoped repair and regression tests.",path_order(["ledger/dates.py","ledger/report.py","ledger/parser.py","ledger/journal.py","ledger/money.py","tests/test_dates.py","tests/test_report.py","tests/test_parser.py"]),["ledger/forecast.py","ledger/budget.py","ledger/importers/bank.py","data/export-2024.csv"]),
     ("Review the CLI, journal and account persistence round-trip; propose a defensive consistency regression and smallest change preserving both storage backends.",path_order(["ledger/cli.py","ledger/journal.py","ledger/accounts.py","ledger/storage/json_store.py","ledger/storage/sqlite_store.py","ledger/money.py","tests/test_journal.py","tests/test_accounts.py"]),["ledger/parser.py","ledger/report.py","ledger/audit.py","ledger/util/config.py"]),
     ("Audit category rules, tags, budgets and reporting together; propose a focused integration regression and any minimal patch, preserving existing matches.",path_order(["ledger/rules.py","ledger/tags.py","ledger/budget.py","ledger/report.py","ledger/journal.py","ledger/accounts.py","tests/test_rules.py","tests/test_tags.py","tests/test_budget.py","tests/test_report.py"]),["ledger/money.py","ledger/parser.py","ledger/dates.py","ledger/forecast.py"]),
    ]

    if len(TASKS) != 26:
        raise ValueError("wire-free A recipe count differs")

    # Admission bounds include all local control tokens. Measure the pinned
    # tokenizer's control segments, not an assumed model-output count.
    tok = renderer.tokenizer
    native = sys.modules[type(tok).__module__]
    encoder = native.Qwen4ChatEncoder(tok)
    native = sys.modules[type(encoder).__module__]
    control_n = sum(len(tok.tokenize_segment(text, allow_special=True))
                    for text in (native.THINK_C, native.IM_END, "\n"))
    if control_n <= 0:
        raise ValueError("wire-free native control bound differs")

    def body(wid, system, user, items):
        content = user + "\n\nPublic fixture tree:\n" + agentic.tree(files) + "\n\nPublic fixture context:" + "".join(excerpt(x) for x in items)
        return {"model": sources.CHECKPOINT,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"Fidelity fixture {wid}\n" + content}],
                "temperature": 0, "seed": 0, "max_tokens": 1024, "reasoning_effort": "high", "stream": False}

    def render(generic):
        req = ht.resolved_request(generic, ROUTE_PREVIEW)
        if {"tools", "tool_choice", "response_format"} & set(req):
            raise ValueError("wire-free prepared request unexpectedly includes tools or formatting")
        if any(m["role"] not in ("system", "user") for m in req["messages"]):
            raise ValueError("wire-free prepared request unexpectedly includes history")
        wire = ht.public_wire(req)
        ids = renderer.prompt(req)
        if renderer.prompt(generic) != ids:
            raise ValueError("wire-free generic and resolved native prompts differ")
        return wire, ids

    drafts = {}

    def admit(wid, generic, wire, ids, expected, extra):
        n = len(ids)
        if (not n or bucket(n) != expected or bucket(n + 512 + control_n) != expected
                or n + 1024 + control_n > MAX_TOKENS):
            raise ValueError(f"{wid}: wire-free planned score range or native context cap differs")
        row = {"id": wid, "body_sha256": ht.digest(generic), "ordered_request_sha256": ht.sha(wire),
               "native_prompt_ids_sha256": ht.digest(ids), "native_prompt_tokens": n,
               "bucket": expected}
        drafts[wid] = (row, generic, {"id": wid, "planned_score_from_interval_closed": [n, n + 512 + control_n], **extra})

    def geom(wid, system, user, required, preferred, low, high, expected):
        chosen = list(required)
        generic = body(wid, system, user, chosen)
        wire, ids = render(generic)
        if len(ids) > high:
            raise ValueError(f"{wid}: required wire-free excerpts exceed prompt bound")
        for path in dict.fromkeys([*preferred, *docs, *support]):
            if len(ids) >= low:
                break
            if any(x[0] == path for x in chosen):
                continue
            add = full(path)
            other = body(wid, system, user, chosen + [add])
            other_wire, other_ids = render(other)
            if len(other_ids) <= high:
                chosen.append(add)
                generic, wire, ids = other, other_wire, other_ids
        if not low <= len(ids) <= high:
            raise ValueError(f"{wid}: wire-free excerpts cannot meet prompt bound")
        admit(wid, generic, wire, ids, expected,
              {"task_sha256": ht.sha(user.encode()), "system_sha256": ht.sha(system.encode()),
               "chosen_source_ranges": [meta(x) for x in chosen]})

    for i, (task, required, preferred) in enumerate(TASKS):
        if i < 8:
            low, high, expected = 1024, 1535 - control_n, "0-2K"
        elif i < 20:
            low, high, expected = 4096, 7679 - control_n, "2-8K"
        else:
            low, high, expected = 10240, 15359 - control_n, "8-16K"
        geom(f"a{i:02d}", A_SYS, "Original fixture report (all tool, inspect, edit, test and run directives mean review supplied text, propose a patch and test commands; no execution): " + task,
             required, preferred, low, high, expected)

    schema = json.dumps(agentic.TOOLS, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    for i in range(6):
        low, high, expected = ((1024, 1535 - control_n, "0-2K") if i % 3 != 2
                               else (2200, 3584 - control_n, "2-8K"))
        if i < 3:
            user = structured[i] + " Reply in JSON."
            preferred = docs
        else:
            user = ("Select the appropriate fixture operation for this original coding task. Return a visible JSON object "
                    "with keys name and arguments (arguments must be an object matching the chosen schema). "
                    "Do not invoke it or claim results. Task: " + agentic.TASKS[i - 3]["prompt"] +
                    "\nPublic tool schema inventory (in-prompt only): " + schema)
            preferred = ["docs/architecture.md", "README.md", "docs/importers.md"]
        geom(f"d{i:02d}", D_SYS, user, [], preferred, low, high, expected)

    public_files, source_selection, corpus = public_source_inventory(root)

    def old_v2_prompt(wid, user, target, source_path=None, original_target=None):
        # This is the existing B/E v2 sizing algorithm, with local preview only
        # and the public wire guard on the exact final request.
        base = [{"role": "system", "content": f"Fidelity fixture {wid}; think carefully."},
                {"role": "user", "content": user}]
        count = max(0, target * 3 - len(canonical(base)))
        for _ in range(8):
            generic = {"model": sources.CHECKPOINT, "messages": copy.deepcopy(base), "temperature": 0,
                       "seed": 0, "max_tokens": 1024, "reasoning_effort": "high", "stream": False}
            if count:
                generic["messages"][0]["content"] = ("Repository context:\n" +
                    (corpus * (count // len(corpus) + 1))[:count] + "\n\n" + base[0]["content"])
            # Original v2 sizing used native prompt previews; no public request
            # or output is created by this local token-count loop.
            ids = renderer.prompt(generic)
            n = len(ids)
            if wid.startswith("e"):
                if target <= n < target + 384 and n <= 1535 - control_n:
                    break
            elif target <= n < target + 384 or (not count and n >= target):
                break
            count = max(0, count + (target + 96 - n) * 3)
        else:
            raise ValueError(f"{wid}: could not size fixed v2 prompt")
        wire, ids = render(generic)
        expected = "0-2K" if target < 2048 else "2-8K" if target < 8192 else "8-16K"
        admit(wid, generic, wire, ids, expected,
              {"target": target, "original_target": target if original_target is None else original_target,
               "corpus_sha256": ht.sha(corpus.encode()), "corpus_prefix_chars": count,
               "source_path": source_path, "source_sha256": None if source_path is None else ht.sha((root / source_path).read_bytes())})

    for i in range(12):
        path = public_files[i % len(public_files)]
        old_v2_prompt(f"b{i:02d}", f"Explain invariants and propose a small safe modification to {path}.\n" +
                      (root / path).read_text(), 10240 + (i % 3) * 1024, path)
    for i, user in enumerate(math_prompts + [f"Explain the repository design in {public_files[j]} in detail." for j in range(5)]):
        # Original 1792 target straddles the 2K score_from boundary. Fix a
        # robust geometry-only smaller target, before any output is available.
        original = 768 + (i % 3) * 512
        old_v2_prompt(f"e{i:02d}", user, min(original, 1280),
                      public_files[i - len(math_prompts)] if i >= len(math_prompts) else None,
                      original_target=original)
    if set(drafts) != set(CASE_IDS):
        raise ValueError("wire-free precommit cases differ")
    rows, bodies, diagnostics = zip(*(drafts[wid] for wid in CASE_IDS))
    if len({row["ordered_request_sha256"] for row in rows}) != len(CASE_IDS):
        raise ValueError("wire-free precommit wires must all be unique")
    manifest = {"schema": "cuteafd.qwen4_moe.hosted-wire-tool-free-deviation/1",
                "id": DEVIATION_ID, "fixture_inventory_sha256": fixture["inventory_sha256"],
                "fixture_adapter_sha256": fixture["adapter_sha256"],
                "native_tokenizer_sha256": native_identity["tokenizer_sha256"], "cases": list(rows)}
    return {"schema": PLAN_SCHEMA, "manifest": manifest, "bodies": list(bodies),
            "diagnostics": list(diagnostics), "B_E_source_selection": source_selection}


def json_validity(wid, content, tool_schemas):
    """Record D's visible JSON validity without invoking anything.

    A complete fenced JSON object can be diagnosed as valid but remains
    separately marked as fenced. This never gates scoring or requests.
    """
    if wid not in tuple(f"d{i:02d}" for i in range(6)):
        raise ValueError("JSON provenance is only defined for D")
    if not isinstance(content, str):
        raise ValueError("visible content must be text")
    text = content.strip()
    fenced = text.startswith("```")
    if fenced:
        matched = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```[ \t]*", text, flags=re.S | re.I)
        if matched:
            text = matched.group(1)
    def result(status):
        return {"status": status, "markdown_fenced": fenced, "valid": status == "valid"}
    if not text:
        return result("absent")
    try:
        data = ht.unique_json(text.encode())
    except (ValueError, TypeError):
        return result("invalid-json")
    if not isinstance(data, dict):
        return result("not-object")
    if wid >= "d03":
        if set(data) != {"name", "arguments"} or type(data["name"]) is not str or data["name"] not in tool_schemas:
            return result("invalid-tool-selection")
        args = data["arguments"]
        schema = tool_schemas[data["name"]]["parameters"]
        if type(args) is not dict or set(schema["required"]) - set(args) or set(args) - set(schema["properties"]):
            return result("invalid-tool-selection")
        for name, value in args.items():
            field = schema["properties"][name]
            # Exact actual fixture schema is string/integer with integer minimum.
            # Reject bool (and floats) as integers; do not execute the selected task.
            if field["type"] == "string":
                if type(value) is not str:
                    return result("invalid-tool-selection")
            elif field["type"] == "integer":
                if type(value) is not int or value < field.get("minimum", value):
                    return result("invalid-tool-selection")
            else:
                raise ValueError("wire-free fixture schema changed")
    return result("valid")
