"""Startup argument rewrites cannot silently fall back to report launch defaults."""
from pathlib import Path
import re

from daemon_sources import all_family_dirs, daemon_rs_files, family_dir, shared_dir

ROOT = Path(__file__).resolve().parents[2]


_TOKENS_RE = re.compile(
    r'''//[^\n]*|/\*[\s\S]*?\*/|\b(?:br|r)(\#*)"[\s\S]*?"\1|"(?:\\[\s\S]|[^"\\])*"|'(?:\\.|[^'\\])' '''.rstrip()
)
_TEST_ATTR_RE = re.compile(r'#\[(?:cfg\(test\)|test)\]')
_SKIP_ATTRS_RE = re.compile(r'(?:\s*#\[(?:[^\[\]]|\[[^\]]*\])*\])*\s*')
_ITEM_HEAD_RE = re.compile(r'(?:(?:pub(?:\([^)]*\))?|async|unsafe)\s+)*(?:mod|fn)\b')
_BRACE_RE = re.compile(r'[{}]')


def _mask_token(match):
    text = match[0]
    if '\n' not in text:
        return ' ' * len(text)
    return '\n'.join(' ' * len(part) for part in text.split('\n'))


def production(source):
    """Mask comments and test items, retaining offsets and later production items."""
    masked = _TOKENS_RE.sub(_mask_token, source)
    # Attributes contain no strings here; keep them available for cfg discovery.
    spans = []
    skip_until = 0
    for match in _TEST_ATTR_RE.finditer(masked):
        if match.start() < skip_until:
            continue
        after_attrs = _SKIP_ATTRS_RE.match(masked, match.end()).end()
        if not _ITEM_HEAD_RE.match(masked, after_attrs):
            continue
        start = masked.find('{', match.end())
        semicolon = masked.find(';', match.end())
        if semicolon >= 0 and (start < 0 or semicolon < start):
            end = semicolon + 1
            spans.append((match.start(), end))
            skip_until = end
            continue
        if start < 0:
            raise AssertionError('test item has no body')
        depth = 1
        end = None
        for brace in _BRACE_RE.finditer(masked, start + 1):
            depth += 1 if brace[0] == '{' else -1
            if depth == 0:
                end = brace.end()
                break
        if end is None:
            raise AssertionError('test item has no body')
        spans.append((match.start(), end))
        skip_until = end
    if not spans:
        return source, masked
    out_src, out_mask, pos = [], [], 0
    for s, e in spans:
        out_src.append(source[pos:s])
        out_src.append(' ' * (e - s))
        out_mask.append(masked[pos:s])
        out_mask.append(' ' * (e - s))
        pos = e
    out_src.append(source[pos:])
    out_mask.append(masked[pos:])
    return ''.join(out_src), ''.join(out_mask)


def argument_fields(source):
    fields = {}
    for match in re.finditer(r'#\[arg\((.*?)\)\]\s*(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:', source, re.S):
        attributes, field = match.groups()
        if re.search(r'\bskip\b', attributes) or not re.search(r'\blong\b', attributes):
            continue
        explicit = re.search(r'\blong\s*=\s*"([^"]+)"', attributes)
        fields[field] = explicit[1] if explicit else field.replace('_', '-')
    return fields


def registry():
    source = (shared_dir(ROOT) / 'bench_seam.rs').read_text()
    block = source.split('const DERIVED_ARGUMENTS:', 1)[1].split('\n];', 1)[0]
    rules = {}
    for family, names in re.findall(r'family:\s*(None|Some\("[^"]+"\)),\s*names:\s*&\[(.*?)\]', block, re.S):
        rules[None if family == 'None' else family.split('"')[1]] = set(re.findall(r'"([^"]+)"', names))
    assert rules and None in rules
    return rules


def rewritten_fields(code):
    """Direct/mutating writes and destructuring writes to parsed argument objects."""
    target = r'\b(?:args|engine_args|resolved|selected_args|context_args)\.(?:\w+\.)*(\w+)'
    for match in re.finditer(target + r'\s*(?:=(?!=|>)|\.(?:clear|take|get_or_insert|push)\()', code):
        yield match[1], match.start()
    for assignment in re.finditer(r'\(([^();]*?)\)\s*=(?!=|>)', code):
        for match in re.finditer(target, assignment[1]):
            yield match[1], assignment.start(1) + match.start()


def test_match_arm_guards_are_not_rewrites():
    code = "match x { Some(source) if source != args.snapshot => args.attention.select(source)?, _ => () }"
    assert list(rewritten_fields(code)) == []
    assert [field for field, _ in rewritten_fields("args.snapshot = source;")] == ["snapshot"]


def cfg_test_modules(path, source):
    """Module files declared as `#[cfg(test)] mod name;` in `path`."""
    tokens = re.compile(r'''//[^\n]*|/\*[\s\S]*?\*/|\b(?:br|r)(\#*)"[\s\S]*?"\1|"(?:\\[\s\S]|[^"\\])*"|'(?:\\.|[^'\\])' '''.rstrip())
    masked = tokens.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), source)
    names = set()
    for match in re.finditer(r'#\[cfg\(test\)\](?:\s*#\[(?:[^\[\]]|\[[^\]]*\])*\])*\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;', masked):
        names.add(match[1])
    stem = path.with_suffix('') if path.name != 'mod.rs' else path.parent
    return {stem / f'{name}.rs' for name in names} | {stem / name / 'mod.rs' for name in names}


def test_every_rewritten_serve_argument_is_marked_derived():
    rules = registry()
    common = {}
    for path in shared_dir(ROOT).rglob('*.rs'):
        common.update(argument_fields(production(path.read_text())[0]))
    missing = []
    for directory in all_family_dirs(ROOT):
        if not directory.is_dir():
            continue
        raw = {path: path.read_text() for path in directory.rglob('*.rs')}
        cfg_test_files = set()
        for path, text in raw.items():
            cfg_test_files.update(cfg_test_modules(path, text))
        sources = {path: production(text) for path, text in raw.items() if path not in cfg_test_files}
        fields = dict(common)
        for source, _ in sources.values():
            fields.update(argument_fields(source))
        derived = rules[None] | rules.get(directory.name, set())
        for path, (_, code) in sources.items():
            # Only parsed argument objects: engine state and request fields are not launch options.
            for field, offset in rewritten_fields(code):
                if field not in fields:
                    continue
                # These are diagnostic-only commands, never dispatched by serve.
                functions = list(re.finditer(r'\bfn\s+(\w+)\s*(?:<[^\n]*>)?\(', code[:offset]))
                function = functions[-1][1] if functions else None
                if path.name in {'packed_check.rs', 'golden.rs', 'host_embedding_qualification.rs'} or function in {'golden', 'run_golden'} or field == 'nll':
                    continue
                if fields[field] not in derived:
                    line = code.count('\n', 0, offset) + 1
                    missing.append(f'{path.relative_to(ROOT)}:{line}: {fields[field]}')
    assert not missing, 'mark rewritten serve arguments in DERIVED_ARGUMENTS:\n' + '\n'.join(missing)


def test_rewrite_scan_keeps_production_after_tests_and_ignores_test_mutations():
    source = '''#[cfg(test)] mod tests { fn fixture() { args.slots = 1; } }
fn normalize() { args.rings = 16; }
#[cfg(test)] fn test() { args.rings = 2; }
#[test] fn standalone() { args.snapshot = fixture(); }
#[test] #[ignore = "needs hardware"] fn ignored() { args.native_lib = fixture(); }
fn later() { args.max_context = 512; }'''
    _, code = production(source)
    assert 'args.slots' not in code
    assert 'args.snapshot' not in code
    assert 'args.native_lib' not in code
    assert 'args.rings = 16' in code
    assert 'args.rings = 2' not in code
    assert 'args.max_context = 512' in code
    assert list(rewritten_fields('(engine_args.draft_context_slots, engine_args.draft_sequences) = capacity();')) == [
        ('draft_context_slots', 1), ('draft_sequences', 34)]
    assert list(rewritten_fields('match value { None if (stages == 0 || args.tp2_dspark_experts) => 0 }')) == []


def test_registry_names_have_runtime_publication_and_family_seam_coverage():
    rules = registry()
    sources = [production(path.read_text())[0] for path in daemon_rs_files(ROOT)]
    sources.append((ROOT / 'rust/crates/cuteafd-bench/src/context.rs').read_text())
    # Publication records may be emitted centrally (KV, placement, prefix and prefill).
    published = set()
    for source in sources:
        published.update(re.findall(r'(?:set_resolved(?:_with_default)?|\.value)\(\s*"([^"]+)"', source))
        # Compact loops publish one (name, value) record per element.
        for loop in re.finditer(r'for \(name, value(?:, default)?\) in \[([\s\S]*?)\]\s*\{', source):
            published.update(re.findall(r'\(\s*"([^"]+)"\s*,', loop[1]))
    # GLM 5.3 Flash flag records are collected by resolved_settings before publication.
    glmf_mod = (family_dir(ROOT, 'glm5_flash') / 'mod.rs').read_text()
    resolved_fn = glmf_mod.split('pub fn resolved_settings(', 1)[1].split('\n}', 1)[0]
    published.update(re.findall(r'\(\s*"([^"]+)"\s*,', resolved_fn))
    missing = set.union(*rules.values()) - published
    assert not missing, f'derived settings without runtime publication: {sorted(missing)}'
    for directory in all_family_dirs(ROOT):
        if directory.name == 'ling33':
            continue  # Its serve.rs is empty before #1398, which removes this exception.
        if directory.is_dir() and (directory / 'serve.rs').exists() or directory.name == 'deepseek_v41':
            source = '\n'.join(path.read_text() for path in directory.rglob('*.rs'))
            assert 'assert_resolved_family_seam(' in source, f'{directory.name}: exercise a CPU startup seam'
