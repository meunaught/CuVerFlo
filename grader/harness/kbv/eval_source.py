"""Reconstruct candidate modules from fixed imports/glue and parsed function items.

No submission imports, attributes, modules, macros or host glue are compiled.
The selected condition controls the exact file set; missing files never fall
back to a reference answer. Scaffolds disclose signatures, never answer bodies.
"""
import re

from .config import ConfigError
from . import contracts, specdiff


CONDITIONS = {
    "E1-S": ("pytorch", ("spec.rs",)), "E1-K": ("pytorch", ("kernel.rs",)),
    "E1-E": ("pytorch", ("spec.rs", "kernel.rs")),
    "E2-S": ("semantics", ("spec.rs",)), "E2-K": ("semantics", ("kernel.rs",)),
    "E2-E": ("semantics", ("spec.rs", "kernel.rs")),
    "E3": ("specification", ("kernel.rs",)),
}


def function_spans(block, fs):
    """Locate whole items, including methods, without accepting nested functions."""
    out = []
    previous = 0
    for f in fs:
        rx = r"\b(?:pub\s+)?(?:(?:open|closed)\s+)?(?:(?:spec|proof)\s+)?fn\s+" + re.escape(f.name) + r"\b"
        matches = list(re.finditer(rx, block[:f.body_offset]))
        if not matches:
            raise ConfigError("unsupported function declaration")
        start = matches[-1].start()
        end = f.body_offset + len(f.body)
        if start < previous:
            raise ConfigError("nested or overlapping function items")
        out.append((start, end))
        previous = end
    return out


def fixed_material(block, fs):
    """Only inert structural declarations and impl wrappers may remain after removing functions.

    This check prevents a parser error from treating an unparsed answer body as
    fixed scaffold material. Structural material must additionally match the
    supplied reference exactly; it is not a submission-controlled namespace.
    """
    remaining = list(block)
    for start, end in function_spans(block, fs):
        remaining[start:end] = ' ' * (end - start)
    text = ''.join(remaining)
    pos = 0
    while text[pos:].strip():
        pos += len(text[pos:]) - len(text[pos:].lstrip())
        attr = re.match(r'#\[derive\(\s*Clone\s*,\s*Copy\s*\)\]\s*', text[pos:])
        if attr:
            pos += attr.end()
        m = re.match(r'(?:pub\s+)?(type|struct|trait|impl)\b', text[pos:])
        if not m:
            raise ConfigError(f'unparsed submission material near {text[pos:pos+100]!r}')
        kind = m[1]
        if kind == 'type':
            depth = 0
            end = pos + m.end()
            while end < len(text):
                ch = text[end]
                if ch in '([': depth += 1
                elif ch in ')]': depth -= 1
                elif ch == ';' and depth == 0: break
                elif ch in '{}': raise ConfigError('unsupported type alias')
                end += 1
            if end == len(text) or re.search(r'\b(fn|const|static|extern)\b', text[pos:end]):
                raise ConfigError('unsupported type alias')
            pos = end + 1
            continue
        opening = text.find('{', pos + m.end())
        if opening < 0:
            raise ConfigError('unsupported structural declaration')
        closing = specdiff._match(text, opening, '{', '}')
        body = text[opening + 1:closing]
        if kind == 'impl' and body.strip():
            raise ConfigError('unparsed implementation material')
        if kind == 'trait' and ('{' in body or '}' in body):
            raise ConfigError('unparsed trait body')
        if kind == 'struct' and re.search(r'\b(fn|let|return|impl|trait|spec|proof)\b', body):
            raise ConfigError('unsupported struct material')
        pos = closing + 1
    return text


def functions(cfg, source, allow_exec=False, reference=None):
    lint, clean, vb, fs = contracts.items(cfg, source)
    block = clean[vb[1]:vb[2]]
    if len(source.encode()) > 1 << 20 or len(fs) > 200:
        raise ConfigError("submission source/function budget exceeded")
    if re.search(r"\b(mod|macro_rules|use|extern|const|static|enum)\b|\b\w+!\s*[\[({]", block):
        raise ConfigError("unsupported item, attribute, macro or name-resolution construct")
    if lint.lint_source(source, "entry-kernel" if allow_exec else "spec"):
        raise ConfigError("submission violates source lint")
    # Function extraction must cover every token, rather than silently drop an
    # unrecognized item and accidentally grade a different program.
    material = fixed_material(block, fs)
    if reference is None:
        if material.strip():
            raise ConfigError('unsupported structural submission material')
    else:
        _, rclean, rvb, rfs = contracts.items(cfg, reference)
        rmaterial = fixed_material(rclean[rvb[1]:rvb[2]], rfs)
        if contracts.norm(material) != contracts.norm(rmaterial):
            raise ConfigError('structural declarations differ from the supplied scaffold')
    original = source[vb[1]:vb[2]]
    result = []
    for f, (start, end) in zip(fs, function_spans(block, fs)):
        text = original[start:end]
        head = block[start:f.body_offset]
        if re.search(r'#\s*\[(?!trigger\])', block[start:end]):
            raise ConfigError('unsupported function attribute')
        if not allow_exec and not re.search(r"\b(spec|proof)\s+fn\b", head):
            raise ConfigError("spec submissions contain only spec/proof functions")
        result.append((f, text))
    return vb, result


def span(block, f, position):
    prefix = block[position:f.body_offset]
    match = re.match(r"\s*(?:pub\s+)?(?:(?:open|closed)\s+)?(?:(?:spec|proof)\s+)?fn\s+" + re.escape(f.name) + r"\b", prefix)
    if not match: raise ConfigError("unsupported function declaration")
    return position + len(prefix) - len(prefix.lstrip()), f.body_offset + len(f.body)


def assemble_spec(cfg, reference, candidate):
    vb, fs = functions(cfg, candidate, reference=reference)
    lint, cleaned, rb, _ = contracts.items(cfg, reference)
    candidate_clean = lint.lex_source(candidate, strings=False)
    cleaned = lint.lex_source(reference, strings=False)
    if contracts.norm(candidate_clean[:vb[0]] + candidate_clean[vb[2] + 1:]) != contracts.norm(cleaned[:rb[0]] + cleaned[rb[2] + 1:]):
        raise ConfigError("specification imports/attributes differ from the supplied scaffold")
    _, target = specdiff.split_spec(reference)
    _, block = specdiff.split_spec(candidate)
    rf, cf = specdiff.spec_fns(target), specdiff.spec_fns(block)
    for name in ("pre", "post"):
        if name not in cf or not specdiff.same_params(cf[name].params, rf[name].params) or cf[name].ret != "bool":
            raise ConfigError(f"public specification signature changed: {name}")
    protected = set()
    lint = contracts.items(cfg, reference)[0]
    for directory in (cfg.root / "gpu_model/src", *[(cfg.root / "lib" / n / "src") for n in cfg.data.get("libs", {}).get("order", [])]):
        for p in directory.glob("*.rs"):
            protected.update(re.findall(r"\bpub\s+(?:open\s+|closed\s+|proof\s+|spec\s+)*fn\s+(\w+)", lint.strip_comments_and_strings(p.read_text())))
    if protected.intersection(f.name for f, _ in fs):
        raise ConfigError("submission shadows a model/library primitive")
    # The hidden reference contributes imports and approved crate attributes,
    # never any function body to a generated specification.
    return reference[:rb[1]] + candidate[vb[1]:vb[2]] + reference[rb[2]:]


def spec_scaffold(cfg, source):
    lint, clean, vb, parsed = contracts.items(cfg, source)
    _, block = specdiff.split_spec(source)
    fs = specdiff.spec_fns(block)
    items = []
    for name in ("pre", "post"):
        f = fs[name]
        head = f.text[:f.text.index("{")]
        items.append(head + "{ /* candidate predicate */ }")
    public = lint.lex_source(source, strings=False)
    structural = fixed_material(clean[vb[1]:vb[2]], parsed)
    return public[:vb[1]] + structural + "\n" + "\n".join(items) + "\n" + public[vb[2]:]


def kernel_scaffold(cfg, e):
    source = e.kernel.root.read_text(encoding="utf-8")
    lint, _, vb, fs = contracts.items(cfg, source)
    import json
    doc = json.loads((e.dir / "kernel/contract.json").read_text())
    block = source[vb[1]:vb[2]]
    # Preserve positions while dropping prose that can describe the answer.
    public = lint.lex_source(source, strings=False)
    replacements = []
    clean = lint.strip_comments_and_strings(block)
    fixed_material(clean, fs)
    for f, (start, end) in zip(fs, function_spans(clean, fs)):
        text = block[start:end]
        if f.name in doc["domain_helpers"]:
            replacement = lint.lex_source(text, strings=False)
        else:
            signature = block[start:f.body_offset]
            if f.name == "launch_meets_spec":
                from .eval_order import policy, signature_options
                signature = signature_options(e, f.name, signature)[-1]
            replacement = lint.lex_source(signature, strings=False) + "{ /* candidate body */ }"
        replacements.append((start,end,replacement))
    public_block = lint.lex_source(block, strings=False)
    for start,end,replacement in reversed(replacements):
        public_block = public_block[:start] + replacement + public_block[end:]
    from .eval_order import policy
    order_policy = policy(e)
    declaration = order_policy.get("declaration")
    if declaration and declaration not in {f.name for f in fs}:
        public_block += f"\npub open spec fn {declaration}() -> Order {{ /* candidate order */ }}"
    return public[:vb[1]] + public_block + public[vb[2]:]


def check_files(directory, condition):
    if condition not in CONDITIONS: raise ConfigError("unknown evaluation condition")
    expected = set(CONDITIONS[condition][1])
    files = set()
    for p in directory.iterdir():
        if p.is_symlink() or not p.is_file(): raise ConfigError("submission must contain regular source files only")
        files.add(p.name)
    if files != expected:
        raise ConfigError(f"condition {condition} requires exactly {sorted(expected)}; got {sorted(files)}")
    for p in directory.iterdir():
        if p.stat().st_size > 1 << 20: raise ConfigError("submission file byte budget exceeded")


def assemble_kernel(cfg, e, source):
    # Inspect the original candidate before reconstructing it. Changes outside
    # the permitted items are rejected, never silently repaired by the grader.
    errors = contracts.check(cfg, e, source)
    if errors: raise ConfigError("; ".join(errors))
    reference = e.kernel.root.read_text(encoding="utf-8")
    vb, fs = functions(cfg, source, True, reference=reference)
    _, _, rb, _ = contracts.items(cfg, reference)
    return reference[:rb[1]] + source[vb[1]:vb[2]] + reference[rb[2]:]
