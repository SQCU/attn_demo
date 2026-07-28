# wildcard.py -- a config value may be a declared DISTRIBUTION instead of a literal.
#
# see docs/wildcard-configs-and-wavelet-srvq.md, part 1. this file is part 1.
#
# the problem it exists for: a sweep currently costs one json file per point, configs/
# already carries twelve, and the two study arms are required to stay diff-minimal. a
# three-way ablation across two arms is six more files that must agree on every field
# except the two that vary. this replaces the six files with two files and a seed.
#
# WHAT THIS IS NOT.  it is not a scheduler, a search strategy, or a stopping rule. it draws
# values and writes down what it drew. bandits and successive halving would CONSUME these
# logs and are a separate thing; nothing here should grow toward them.
#
# ------------------------------------------------------------------------------------------
# THE THREE PROPERTIES, and the named failure each one prevents
# ------------------------------------------------------------------------------------------
#
# 1. REPRODUCIBLE.  resolve(spec, seed) is a pure function of (spec, seed). the rng is
#    random.Random -- a Mersenne Twister seeded with an explicit integer -- and is NOT
#    torch's global generator, which the trainer also consumes. if the draws came off
#    torch's generator then inserting one extra torch.randn anywhere before startup would
#    silently change which config ran, and the config would still claim to be the same file.
#    the seed material is hashed with sha256, not with python's hash(), because hash() of a
#    str is salted per process (PYTHONHASHSEED) and would not survive a machine change.
#
# 2. GROUP-SCOPED, NOT RUN-SCOPED.  the two study arms differ only by the `mtp` block. the
#    seed is a GROUP seed shared by every arm of a comparison, so every arm resolves every
#    shared key identically.
#
#    WHY, STATED HONESTLY.  this is BLOCKING -- a paired design -- and it buys VARIANCE
#    REDUCTION, not freedom from bias. drawing a nuisance variable (say the wavelet family)
#    independently of the treatment does not confound the treatment effect; it MARGINALIZES
#    over it. confounding needs the nuisance to correlate with the arm, and an independent
#    per-run draw does not. per-run draws would give an unbiased estimate of the MTP effect
#    AVERAGED over the family distribution, which is arguably the more general result. the
#    cost of per-run draws is variance, not bias.
#
#    so group-scoping holds the nuisance fixed WITHIN a pair, which reduces the variance of
#    the per-pair estimate by however much variance the nuisance actually explains. HOW MUCH
#    THAT IS HERE IS UNMEASURED, and there is weak evidence it may be little: in the one real
#    arm pair we have run, the codec's utilization trajectories were near-identical across
#    the arms (0.3576 -> 0.0544 base, 0.3637 -> 0.0514 mtp), i.e. the tokenizer looks weakly
#    coupled to the arm. it is still the right DEFAULT -- a paired design is never worse in
#    expectation and costs nothing to arrange -- but no claim is made that it matters.
#
#    it has a cost worth naming: holding the family fixed within a pair means the
#    family x MTP INTERACTION is only estimable by deliberately running all three blocks,
#    never incidentally.
#
#    the doc's pseudocode gets the shared-key property by walking in a canonical order off
#    ONE rng stream. this file walks in that canonical order AND ALSO derives a separate rng
#    per site from sha256(group_seed, pointer). that is strictly stronger, and the difference
#    is load bearing for exactly the case the study is: arm 2 has an `mtp` block and arm 1
#    does not, so if arm 2 ever wildcards anything under `mtp`, a single shared stream would
#    consume a draw at "model_config.mtp.*" that arm 1 never consumes -- and since "mtp"
#    sorts before "srvq", every srvq draw after it would desync between the arms. one stream
#    makes the blocking depend on the two files having identical wildcard SETS; per-site
#    seeding makes it depend only on the pointer, which is what "shared key" actually means.
#    the canonical walk is kept regardless: it fixes the order of the resolution log and it
#    is what the ordering test is written against.
#
#    an arm-VARYING key -- unblocked draws, marginalizing over the nuisance rather than
#    holding it fixed -- is a legitimate design and not a mistake, but nothing asks for it
#    yet and it is not built. note that per-site seeding puts it one line away if it is ever
#    wanted (a per-site seed of (group_seed, run_name, pointer) instead of
#    (group_seed, pointer) unblocks exactly the sites that opt in); that is an observation,
#    not an interface, and there is no way to ask for it today.
#
# 3. VALIDATED TWICE.  a wildcard is not a legal schema value, so the concrete result is
#    validated after resolution by the existing by-value schema. that alone is not enough:
#    it only ever checks the value that was DRAWN. {"$choice": ["rmsnorm", "layernorm", "banana"]}
#    would then pass on two runs in three and fail on the third, hours later, on a machine
#    nobody is watching. so every wildcard is ALSO validated at DECLARATION time, against
#    the same Key table, for every value it can produce:
#      * $choice        -- every candidate is checked individually.
#      * $uniform etc.  -- the range ENDPOINTS are checked against the Key's lo/hi. the
#                          distributions here are all monotone in their endpoints and their
#                          support is the closed interval, so endpoints in-bounds is exactly
#                          "every value it can produce is in-bounds". a range that straddles
#                          a schema bound is rejected at declaration.
#      * $ref           -- the target path must exist. its VALUE is whatever the target
#                          resolves to, so it is covered by the post-resolution validation.
#
# ------------------------------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------------------------------
# a pointer is a dotted path: "model_config.srvq.rounds", list indices as integer segments
# ("model_config.srvq.prefix_depth_probabilities.3"). the doc says "json_pointer" for the
# resolution log and dotted for $ref; two syntaxes for one concept is how a grep stops
# working, so it is dotted in both places. a key containing a "." would be ambiguous and is
# rejected at declaration time rather than silently mis-parsed.
#
# this module must not import torch. it is config machinery, it runs once at startup, and
# config_utils/model_schema/srvq_schema are all torch-free for the same reason.

import copy
import hashlib
import json
import math
import os
import random

from config_utils import ConfigError, Key, check_value, is_doc_key

__all__ = [
    "WildcardError", "DISTRIBUTION_KEYS", "MODIFIER_KEYS",
    "is_wildcard", "iter_wildcards", "path_get", "has_wildcards",
    "validate_wildcard_declarations", "resolve", "resolve_config_file",
    "Resolution", "RESOLVED_CONFIG_NAME", "RESOLUTION_LOG_NAME",
]


class WildcardError(ConfigError):
    """raised on a malformed wildcard declaration, or one whose support leaves the schema.

    a subclass of ConfigError so that a caller which already handles config errors -- every
    caller of merge_config does -- keeps handling this one."""


# the $-keys that DECLARE a distribution. an object carrying exactly one of these is a
# wildcard; an object carrying two of them is a config whose author meant one thing and
# wrote another, and it is an error rather than a precedence rule nobody would remember.
DISTRIBUTION_KEYS = ("$choice", "$uniform", "$loguniform", "$intuniform", "$ref")
# keys that MODIFY a distribution rather than declaring one.
MODIFIER_KEYS = {"$choice": ("$p",)}

RESOLVED_CONFIG_NAME = "resolved_config.json"
RESOLUTION_LOG_NAME = "resolution.json"


# ==========================================================================================
# detection and canonical traversal
# ==========================================================================================

def is_wildcard(value):
    """true for a json object carrying a distribution $-key.

    anything else -- a scalar, a list, an object with no $-key -- is a LITERAL and is left
    alone. that is the whole opt-in rule and it is deliberately syntactic: no config value
    can become a wildcard by accident, because no legal key in this repo's schemas begins
    with '$'."""
    return isinstance(value, dict) and any(k in value for k in DISTRIBUTION_KEYS)


def _kind(spec):
    """the one distribution key of a wildcard, or a WildcardError naming the problem."""
    found = [k for k in DISTRIBUTION_KEYS if k in spec]
    if len(found) != 1:
        raise WildcardError(
            f"a wildcard must declare exactly one of {list(DISTRIBUTION_KEYS)}, "
            f"got {found}")
    return found[0]


def _join(prefix, segment):
    return f"{prefix}.{segment}" if prefix else str(segment)


def iter_wildcards(config, prefix=""):
    """(pointer, spec) for every wildcard in `config`, in CANONICAL order.

    canonical = depth-first, dict keys SORTED, list items in index order. sorting is the
    point: json preserves insertion order and python dicts preserve it too, so two files
    that differ only in the order two keys were typed would otherwise draw different values
    and there would be no diff to explain it.

    documentation keys ('_'-prefixed, see config_utils.is_doc_key) are not traversed. they
    are prose; a wildcard inside one would resolve into a value nothing reads."""
    if is_wildcard(config):
        yield prefix, config
        return
    if isinstance(config, dict):
        for key in sorted(config):
            if is_doc_key(key):
                continue
            if not isinstance(key, str):
                raise WildcardError(f"config key {key!r} at {prefix!r} is not a string")
            if "." in key:
                raise WildcardError(
                    f"config key {key!r} at {prefix or '<root>'} contains a '.', which "
                    f"would make the wildcard pointer {_join(prefix, key)!r} ambiguous")
            yield from iter_wildcards(config[key], _join(prefix, key))
    elif isinstance(config, list):
        for i, item in enumerate(config):
            yield from iter_wildcards(item, _join(prefix, i))


def has_wildcards(config):
    return any(True for _ in iter_wildcards(config))


def path_get(config, path):
    """read a dotted path. raises WildcardError naming the path if it does not exist."""
    node = config
    walked = []
    for segment in path.split("."):
        walked.append(segment)
        if isinstance(node, dict):
            if segment not in node:
                raise WildcardError(
                    f"path {path!r} does not exist: {'.'.join(walked)!r} is not a key of "
                    f"the object at {'.'.join(walked[:-1]) or '<root>'} "
                    f"(keys: {sorted(node)})")
            node = node[segment]
        elif isinstance(node, list):
            if not segment.lstrip("-").isdigit() or not -len(node) <= int(segment) < len(node):
                raise WildcardError(
                    f"path {path!r} does not exist: {segment!r} is not an index into the "
                    f"{len(node)}-element list at {'.'.join(walked[:-1]) or '<root>'}")
            node = node[int(segment)]
        else:
            raise WildcardError(
                f"path {path!r} does not exist: {'.'.join(walked[:-1]) or '<root>'} is a "
                f"{type(node).__name__}, which has no member {segment!r}")
    return node


def _path_set(config, path, value):
    segments = path.split(".")
    node = config
    for segment in segments[:-1]:
        node = node[int(segment)] if isinstance(node, list) else node[segment]
    last = segments[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


# ==========================================================================================
# the rng
# ==========================================================================================

def site_rng(group_seed, pointer):
    """the rng for ONE wildcard site. pure function of (group_seed, pointer).

    NOT torch's global generator (property 1) and not one shared stream (property 2, see the
    header). sha256 rather than hash(): hash() of a str is salted per interpreter process,
    so a shared stream keyed on it would not reproduce on the next machine, or the next
    morning."""
    material = f"{group_seed}\x00{pointer}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16], "big"))


# ==========================================================================================
# declaration-time validation
# ==========================================================================================

def _check_number(spec, kind, pointer):
    """the [lo, hi] of a continuous/integer wildcard, checked for being a range at all."""
    bounds = spec[kind]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise WildcardError(f"{pointer}: {kind} takes [lo, hi], got {bounds!r}")
    lo, hi = bounds
    for b in (lo, hi):
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise WildcardError(f"{pointer}: {kind} bounds must be numbers, got {bounds!r}")
    if lo > hi:
        raise WildcardError(f"{pointer}: {kind} has lo > hi: {bounds!r}")
    if kind == "$intuniform":
        for b in (lo, hi):
            if not float(b).is_integer():
                raise WildcardError(
                    f"{pointer}: $intuniform bounds must be whole numbers, got {bounds!r}")
    if kind == "$loguniform" and lo <= 0:
        raise WildcardError(
            f"{pointer}: $loguniform is log-spaced and needs lo > 0, got {bounds!r}")
    return lo, hi


def _schema_errors(key, value, pointer, why):
    errors = check_value(key, value)
    if errors:
        raise WildcardError(
            f"{pointer}: {why} is not a legal value for schema key {key.name!r}:\n  - "
            + "\n  - ".join(errors))


def default_key_for_path(path):
    """dotted path -> the schema Key that governs it, or None if nothing declares it.

    this is the join between the wildcard syntax and the by-value schema the repo already
    has. three tables answer for three prefixes, and they are looked up rather than
    duplicated -- a fourth nested block gets one line here and no new validation code.

    None means "no schema declares this path", which is NOT an error: the top level of a
    config file is Hyperparameters dataclass fields, which have no Key table. the caller may
    supply its own resolver (loader does, for exactly that case)."""
    # imported here, not at module scope: model_schema imports srvq_schema, and keeping the
    # import local means `import wildcard` costs nothing for a caller that never validates.
    from model_schema import FORK_MODEL_CONFIG_SCHEMA, MTP_SCHEMA
    from srvq_schema import SRVQ_SCHEMA

    tables = {
        "model_config": FORK_MODEL_CONFIG_SCHEMA,
        "model_config.mtp": MTP_SCHEMA,
        "model_config.srvq": SRVQ_SCHEMA,
    }
    parent, _, leaf = path.rpartition(".")
    for name, table in tables.items():
        if parent == name:
            for key in table:
                if key.name == leaf:
                    return key
            raise WildcardError(
                f"{path}: {leaf!r} is not a key of {name} "
                f"(known: {sorted(k.name for k in table)})")
    return None


def validate_wildcard_declarations(config, key_for_path=default_key_for_path):
    """check every wildcard in `config` at DECLARATION time. returns the pointers checked.

    this is the half of property 3 that the post-resolution schema check cannot do, because
    the post-resolution check only ever sees the value that was drawn. raises WildcardError
    on the FIRST malformed declaration -- unlike the by-value validators, which report every
    problem at once, because a malformed wildcard is a syntax error in one place rather than
    a config that has drifted across many."""
    seen = []
    for pointer, spec in iter_wildcards(config):
        kind = _kind(spec)
        allowed = set(MODIFIER_KEYS.get(kind, ())) | {kind}
        extra = sorted(k for k in spec if k not in allowed)
        if extra:
            raise WildcardError(
                f"{pointer}: a {kind} wildcard accepts only {sorted(allowed)}, "
                f"got extra key(s) {extra}. an object with a $-key is a wildcard and "
                f"nothing else; it cannot also carry literal keys.")
        key = key_for_path(pointer)

        if kind == "$choice":
            values = spec["$choice"]
            if not isinstance(values, list) or not values:
                raise WildcardError(
                    f"{pointer}: $choice takes a non-empty list, got {values!r}")
            for v in values:
                if is_wildcard(v):
                    raise WildcardError(
                        f"{pointer}: a $choice candidate is itself a wildcard ({v!r}). "
                        f"nested distributions are not supported -- their draws would have "
                        f"no pointer of their own and so could not be logged or $ref'd.")
            weights = spec.get("$p")
            if weights is not None:
                if not isinstance(weights, list) or len(weights) != len(values):
                    raise WildcardError(
                        f"{pointer}: $p must have one weight per $choice candidate "
                        f"({len(values)}), got {weights!r}")
                bad = [w for w in weights
                       if isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0]
                if bad:
                    raise WildcardError(
                        f"{pointer}: $p weights must be non-negative numbers, got {bad!r}")
                if sum(weights) <= 0:
                    raise WildcardError(
                        f"{pointer}: $p sums to 0, so every candidate is impossible")
            if key is not None:
                for v in values:
                    _schema_errors(key, v, pointer, f"$choice candidate {v!r}")

        elif kind == "$ref":
            target = spec["$ref"]
            if not isinstance(target, str) or not target:
                raise WildcardError(f"{pointer}: $ref takes a dotted path, got {target!r}")
            if target == pointer:
                raise WildcardError(f"{pointer}: $ref points at itself")
            path_get(config, target)     # raises, naming the path, if it does not exist

        else:
            lo, hi = _check_number(spec, kind, pointer)
            if key is not None:
                # a continuous draw into an int-only or choice-restricted key can never be
                # right, and saying so here is much better than a type error on the run that
                # happens to draw 3.0000001.
                types = key.types if isinstance(key.types, tuple) else (key.types,)
                if key.choices is not None:
                    raise WildcardError(
                        f"{pointer}: schema key {key.name!r} takes one of "
                        f"{list(key.choices)}, so a {kind} range cannot produce a legal "
                        f"value. use $choice.")
                if kind != "$intuniform" and float not in types:
                    raise WildcardError(
                        f"{pointer}: schema key {key.name!r} is {types[0].__name__}-typed, "
                        f"so {kind} would draw an illegal value. use $intuniform.")
                # THE ENDPOINT CHECK.  every distribution here is supported on the closed
                # interval [lo, hi] and the schema's own constraint is an interval too, so
                # "both endpoints in-schema" is exactly "every drawable value in-schema".
                # a range straddling a bound fails on the endpoint that crosses it.
                for name, b in (("lo", lo), ("hi", hi)):
                    probe = int(b) if kind == "$intuniform" else float(b)
                    _schema_errors(key, probe, pointer, f"the {name} endpoint {probe!r}")
        seen.append(pointer)
    return seen


# ==========================================================================================
# resolution
# ==========================================================================================

def _draw(spec, kind, rng):
    if kind == "$choice":
        values = spec["$choice"]
        weights = spec.get("$p")
        if weights is None:
            value = values[rng.randrange(len(values))]
        else:
            value = rng.choices(values, weights=weights, k=1)[0]
        # deep copy: a list-valued candidate would otherwise be SHARED with the spec, and a
        # later mutation of the resolved config would edit the declaration too.
        return copy.deepcopy(value)
    lo, hi = spec[kind]
    if kind == "$uniform":
        return rng.uniform(lo, hi)
    if kind == "$loguniform":
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    if kind == "$intuniform":
        return rng.randint(int(lo), int(hi))
    raise WildcardError(f"unknown wildcard kind {kind!r}")


def resolve(config, group_seed):
    """(concrete_config, resolution_log). PURE: same (config, group_seed) -> same output.

    `config` is not mutated. the log is a list of {pointer, spec, value, group_seed} in the
    canonical order the draws were made, which is what makes "which family did run 7 use" a
    grep and "every run that drew cdf97" a filter, instead of a filename convention nobody
    maintained.

    $ref is resolved LAST, after every drawn value is concrete, and then repeatedly, so a
    $ref may point at another $ref. a cycle raises rather than spinning."""
    if not isinstance(group_seed, int) or isinstance(group_seed, bool):
        raise WildcardError(
            f"group_seed must be an int, got {type(group_seed).__name__} ({group_seed!r})")
    out = copy.deepcopy(config)
    log = []

    sites = list(iter_wildcards(out))
    refs = [(p, s) for p, s in sites if _kind(s) == "$ref"]
    draws = [(p, s) for p, s in sites if _kind(s) != "$ref"]

    for pointer, spec in draws:
        kind = _kind(spec)
        value = _draw(spec, kind, site_rng(group_seed, pointer))
        _path_set(out, pointer, value)
        log.append({"pointer": pointer, "spec": copy.deepcopy(spec), "value": value,
                    "group_seed": group_seed})

    # refs, to a fixed point. each pass resolves every ref whose target is already concrete;
    # a pass that resolves nothing while refs remain is a cycle.
    pending = refs
    while pending:
        progressed = []
        for pointer, spec in pending:
            target = path_get(out, spec["$ref"])
            if is_wildcard(target):
                continue
            value = copy.deepcopy(target)
            _path_set(out, pointer, value)
            log.append({"pointer": pointer, "spec": copy.deepcopy(spec), "value": value,
                        "group_seed": group_seed})
            progressed.append((pointer, spec))
        if not progressed:
            raise WildcardError(
                "$ref cycle: none of "
                + ", ".join(f"{p} -> {s['$ref']}" for p, s in pending)
                + " can be resolved, because each points at another unresolved $ref")
        pending = [x for x in pending if x not in progressed]

    remaining = [p for p, _ in iter_wildcards(out)]
    if remaining:
        # cannot happen: every site found is either drawn or ref-resolved above. asserted
        # anyway, because "the resolved config is concrete" is the property the persisted
        # file's whole claim to being runnable rests on.
        raise WildcardError(f"resolution left wildcards at {remaining}")
    return out, log


class Resolution:
    """what a run resolved, and where it gets written.

    two files, per the design doc:
      resolved_config.json  the fully concrete config -- RUNNABLE AS IS. feeding it back
                            reproduces the run, and re-resolving it is a fixed point.
      resolution.json       [{pointer, spec, value, group_seed}, ...] -- the post-facto
                            discovery record.
    """

    def __init__(self, resolved_config, log, group_seed, source=None):
        self.resolved_config = resolved_config
        self.log = log
        self.group_seed = group_seed
        self.source = source

    def write(self, directory):
        """write both files into `directory`. returns the two paths."""
        os.makedirs(directory, exist_ok=True)
        resolved_path = os.path.join(directory, RESOLVED_CONFIG_NAME)
        log_path = os.path.join(directory, RESOLUTION_LOG_NAME)
        payload = dict(self.resolved_config)
        with open(resolved_path, "w") as f:
            json.dump(payload, f, indent=4, sort_keys=False)
            f.write("\n")
        with open(log_path, "w") as f:
            json.dump({"group_seed": self.group_seed, "source": self.source,
                       "resolutions": self.log}, f, indent=4)
            f.write("\n")
        return resolved_path, log_path


def resolve_config_file(config_data, group_seed, key_for_path=default_key_for_path,
                        source=None):
    """the whole part-1 path for one config file: validate declarations, then resolve.

    declaration validation runs even when the file has no wildcards at all -- it is O(0)
    then -- and a file with no wildcards comes back byte-identical, which is the property
    that lets this sit unconditionally in the loader's config path."""
    validate_wildcard_declarations(config_data, key_for_path=key_for_path)
    resolved, log = resolve(config_data, group_seed)
    return Resolution(resolved, log, group_seed, source=source)
