"""Inventory Newton or migrate the three reviewed workspaces. Never submit or change jobs."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

# Keep these names in sync with newton_layout.paths. This file travels by itself.
CENTRAL = ("execution", "results", "embeddings", "datasets", "models", "archive")
SWAPS = "encoder-swaps"
RPI = "partner-tasks-rpi2241-newton"
PAIRS = "pair-tables-newton"
FUNGAL = "fusion-mechanisms-fungal-gates"
PROJECTION = "stream-projection-widths"
NESTED = "ecoli-rna-extension/nucleicbert"
NAMES = {
    SWAPS: SWAPS, RPI: "partner-tasks-rpi2241", PAIRS: "pair-tables",
    FUNGAL: "fungal-gates", PROJECTION: PROJECTION,
    "grouped-stability": "grouped-stability", "coupled-mamba-newton": "coupled-mamba",
    "selective-correction": "selective-correction", "regbn": "regbn",
    "fusion-mechanisms": "fusion-mechanisms", "rna-encoder-swaps": "rna-encoder-swaps",
    "ecoli-rna-extension": "ecoli-rna-extension", NESTED: "ecoli-nucleicbert",
    "model-cache": "model-cache",
}
# Include external inputs even if Slurm only shows the script and working directory.
NEEDS = {
    PROJECTION: {SWAPS}, FUNGAL: {SWAPS}, "regbn": {SWAPS, RPI},
    "selective-correction": {SWAPS, RPI}, "coupled-mamba-newton": {SWAPS},
    "grouped-stability": {SWAPS}, "fusion-mechanisms": {SWAPS, "grouped-stability"},
    "rna-encoder-swaps": {SWAPS}, "ecoli-rna-extension": {SWAPS, "rna-encoder-swaps"},
    "model-cache": set(), NESTED: {SWAPS, "ecoli-rna-extension"},
}
JOBS = {"t49-": PROJECTION, "selective-": "selective-correction", "regbn-": "regbn",
        "kiba-": PAIRS, "davis-": PAIRS, "fungal-gates": FUNGAL}
ROUTES = {
    SWAPS: {"Code/stage3/embeddings": "embeddings/coding-sequences"},
    "fusion-mechanisms": {"token_caches": "embeddings/full-transcripts",
                          "inputs/mrnabench": "datasets/full-transcripts"},
    PAIRS: {"inputs/pair_entities": "embeddings/molecular-pairs",
            "inputs": "datasets/molecular-pairs"},
    RPI: {"inputs/pair_entities": "embeddings/molecular-pairs",
          "inputs": "datasets/molecular-pairs"},
}
for key in ("rna-encoder-swaps", "ecoli-rna-extension", NESTED):
    ROUTES[key] = {"extension_embeddings": "embeddings/extensions/" + NAMES[key]}


def size(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return "{:.2f} {}".format(n, unit)
        n /= 1024


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def queue(account):
    """Union our jobs across accounts with visible jobs in the shared allocation."""
    jobs = {}
    for selector in (["-u", getpass.getuser()], ["-A", account]):
        cmd = ["squeue", "-h", "-r", "-o", "%i|%u|%j|%T|%R|%Z|%o"] + selector
        output = subprocess.check_output(cmd, universal_newlines=True, timeout=45)
        for line in output.splitlines():
            fields = line.split("|", 6)
            if len(fields) != 7 or not all(fields[:4]):
                raise ValueError("Incomplete Slurm record")
            jobs[fields[0]] = fields
    return list(jobs.values())


def protections(root, rows, needs):
    protected = defaultdict(set)
    unresolved = []
    for job, user, name, state, reason, cwd, command in rows:
        text = cwd + " " + command
        found = set()
        for key, alias in NAMES.items():
            for part in (key, "execution/" + alias, "results/" + alias):
                if re.search(r"/" + re.escape(part) + r"(?=/|\s|$)", text):
                    found.add(key)
        own = user == getpass.getuser()
        if own:
            found.update(key for prefix, key in JOBS.items() if name.startswith(prefix))
        if not found and (own or str(root) in text or str(Path.home() / root.name) in text):
            unresolved.append(job)
        if found:
            found.add("model-cache")
        while found:
            key = found.pop()
            if job in protected[key]:
                continue
            protected[key].add(job)
            found.update(needs.get(key, ()))
            if key == "ecoli-rna-extension":
                found.add(NESTED)
    return protected, unresolved


def inventory(root):
    """Never descend into symlinks or nested mounts. Report partial scans."""
    files, issues, dirs = {}, [], set()
    device = root.stat().st_dev

    def visit(folder):
        try:
            with os.scandir(str(folder)) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    name = path.relative_to(root).as_posix()
                    try:
                        # DirEntry.stat can omit device and inode numbers on Windows.
                        info = path.lstat()
                        if info.st_dev != device or stat.S_ISLNK(info.st_mode):
                            issues.append((name, "link or different filesystem"))
                        elif stat.S_ISDIR(info.st_mode):
                            dirs.add(name)
                            visit(path)
                        elif stat.S_ISREG(info.st_mode):
                            files[name] = info
                        else:
                            issues.append((name, "special file"))
                    except OSError as exc:
                        issues.append((name, str(exc)))
        except OSError as exc:
            issues.append((folder.relative_to(root).as_posix(), str(exc)))

    visit(root)
    return files, dirs, issues


def split(name):
    if name.startswith(NESTED + "/"):
        return NESTED, name[len(NESTED) + 1:]
    top, _, tail = name.partition("/")
    return top, tail


def destination(key, tail):
    if key == "model-cache":
        return "models/pretrained/" + tail
    alias = NAMES[key]
    for prefix, target in ROUTES.get(key, {}).items():
        if tail.startswith(prefix + "/"):
            return target + tail[len(prefix):]
    if tail.startswith("outputs/"):
        prefix = "outputs/" if key in (SWAPS, "rna-encoder-swaps", "ecoli-rna-extension", NESTED) else ""
        return "results/" + alias + "/" + prefix + tail[8:]
    return "execution/" + alias + "/" + tail


def manifest(root, files, key):
    """Only trust declared names inside the inventoried workspace. Never execute a package."""
    snapshot = key + "/source-snapshot.json"
    sums = key + "/SHA256SUMS"
    if snapshot in files:
        entries = json.loads((root / snapshot).read_bytes())["files"]
        pairs = [(item["destination"], item.get("sha256", item.get("initial_copy_sha256")))
                 for item in entries]
    elif sums in files:
        pairs = []
        for line in (root / sums).read_text(encoding="utf-8").splitlines():
            value, name = line.split("  ", 1)
            pairs.append((name, value))
    else:
        return {}
    if not pairs or len(dict(pairs)) != len(pairs):
        raise ValueError("empty or repeated manifest entries")
    for name, value in pairs:
        if key + "/" + name not in files or not re.fullmatch("[0-9a-f]{64}", value or ""):
            raise ValueError("missing source or invalid hash: " + name)
    return dict(pairs)


def discover(root, files):
    needs = {key: set(NEEDS.get(key, ())) for key in NAMES}
    evidence = set()
    for name, info in files.items():
        key, tail = split(name)
        if key == "execution":
            key = next((k for k, v in NAMES.items() if tail.startswith(v + "/")), key)
        if key not in NAMES or tail.startswith(("outputs/", "tests/")):
            continue
        if not tail.endswith((".sh", ".sbatch", ".sbatch.example", ".py")) or info.st_size > 524288:
            continue
        text = (root / name).read_text(encoding="utf-8", errors="replace")
        # The vendored implementation belongs to this package, not a sibling workspace.
        text = text.replace("third_party/regbn", "third_party/local_dependency")
        for other in NAMES:
            if key != other and re.search(r"/" + re.escape(other) + r"(?=[/\s\"'}]|$)", text):
                needs[key].add(other)
                evidence.add((name, other))
    return needs, sorted(evidence)


def same_file_data(root, left, right, files):
    a, b = files[left], files[right]
    if a.st_size != b.st_size:
        return False
    if os.path.samestat(a, b):
        return True
    equal = sha(root / left) == sha(root / right)
    for name in (left, right):
        now = (root / name).lstat()
        old = files[name]
        if not os.path.samestat(old, now) or (old.st_size, old.st_mtime_ns) != (now.st_size, now.st_mtime_ns):
            raise ValueError("Changed during comparison: " + name)
    return equal

def cache_groups(files):
    """Group by relative file inventory, never infer scientific interchangeability."""
    groups = defaultdict(dict)
    for name, info in files.items():
        key, tail = split(name)
        dest = destination(key, tail) if key in NAMES else name
        if not dest.startswith("embeddings/"):
            continue
        parent = name.rpartition("/")[0]
        if parent:
            groups[parent][name.rpartition("/")[2]] = info.st_size
    matches = defaultdict(list)
    for parent, members in groups.items():
        if not any(n.endswith((".npz", ".pt", ".npy", ".safetensors", ".bin", ".h5")) for n in members):
            continue
        matches[tuple(sorted(members.items()))].append(parent)
    return [(members, sorted(paths)) for members, paths in matches.items() if len(paths) > 1]


def compare_caches(root, files, deep, protected, blocked):
    groups = cache_groups(files)
    print("\nCACHE FILE GROUPS with identical names and sizes:", len(groups))
    print("Direct files in each directory only. Check extraction records before reuse.")
    for members, paths in groups:
        print(" ", size(sum(n for _, n in members)), "each:", " | ".join(paths))
        if not deep:
            continue
        owners = {split(p + "/file")[0] for p in paths}
        if blocked or protected.keys() & owners or ("embeddings" in owners and protected):
            print("    Deferred due to jobs or incomplete scan")
            continue
        for other in paths[1:]:
            same = all(same_file_data(root, paths[0] + "/" + n, other + "/" + n, files)
                       for n, _ in members)
            print("   ", other, "matches first directory" if same else "different content")


def report(root, mode, account, deep=False):
    print("READ ONLY |", root, "| sizes are logical file bytes")
    files, dirs, issues = inventory(root)
    needs, evidence = discover(root, files)
    error = None
    try:
        rows = queue(account)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        rows, error = [], str(exc)
    protected, unknown = protections(root, rows, needs)
    blocked = bool(error or unknown or any(name == "." for name, _ in issues))
    print("\nVISIBLE SLURM JOBS (including pending and held)")
    if error:
        print("QUEUE UNKNOWN:", error)
    others = Counter()
    referenced = {j for jobs in protected.values() for j in jobs}
    for job, user, name, state, reason, _, _ in sorted(rows):
        if user == getpass.getuser() or job in referenced or job in unknown:
            print(job, user, name, state, reason)
        else:
            others[user, state] += 1
    for (user, state), count in sorted(others.items()):
        print(user, state, count, "other tasks")
    if unknown:
        print("Unresolved job paths:", ", ".join(unknown))
    if blocked:
        print("DEFER ALL: incomplete job or root information.")
    by_owner = defaultdict(list)
    for name in files:
        by_owner[split(name)[0]].append(name)
    for name in dirs:
        if "/" not in name or name == NESTED:
            by_owner[name]
    print("\nINVENTORY | nested NucleicBERT counted separately")
    for key, paths in sorted(by_owner.items()):
        print("{:36} {:6} files {:>13}".format(key, len(paths), size(sum(files[n].st_size for n in paths))))
    print("\nPROTECTED WORKSPACES AND THEIR INPUTS")
    for key, jobs in sorted(protected.items()):
        print(key, "<-", ", ".join(sorted(jobs)))
    print("\nKNOWN OR POSSIBLE DEPENDENCIES")
    for key, deps in sorted(needs.items()):
        if key in by_owner and deps:
            print(key, "uses", ", ".join(sorted(deps)))
    for name, key in evidence[:20]:
        print("  path reference:", name, "->", key)
    if issues:
        print("Skipped links, special files or inaccessible paths:", len(issues))
        for name, why in issues[:12]:
            print(" ", name, why)
    if mode == "audit":
        return 2 if blocked else 0

    print("\nPROPOSED ROUTES | existing package snapshots stay with their code")
    assignments = defaultdict(list)
    manifests = {}
    invalid = {}
    for key in NAMES:
        if key in by_owner:
            try:
                manifests[key] = manifest(root, files, key)
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                invalid[key] = str(exc)
        for name in by_owner.get(key, ()):
            dest = destination(key, split(name)[1])
            assignments[dest].append(name)

    potential = 0
    failed = blocked
    for key in sorted(by_owner):
        if key in CENTRAL or key in ("newton_workspace.py", "verify-fungal-gates.zip"):
            continue
        if key not in NAMES:
            print("REVIEW unrecognized item:", key)
            continue
        paths = by_owner[key]
        reasons = []
        if key == "model-cache" or key in ROUTES or key == NESTED:
            reasons.append("shared inputs or nested layout")
        if key == "ecoli-rna-extension" and NESTED in dirs:
            reasons.append("nested NucleicBERT package")
        declared = manifests.get(key, {})
        if key != "model-cache" and not declared:
            reasons.append("manifest: " + invalid.get(key, "missing"))
        if any(not destination(key, n).startswith("execution/") for n in declared):
            reasons.append("keep packaged inputs with their source snapshot")
        if not paths:
            reasons.append("no files")
        if any(key in deps for other, deps in needs.items() if other in by_owner):
            reasons.append("possible downstream readers")
        targets = ("execution/" + NAMES[key], "results/" + NAMES[key])
        touched = (key,) + targets + tuple(ROUTES.get(key, {}).values())
        unsafe = any(any(n == p or n.startswith(p + "/") or p.startswith(n + "/")
                         for p in touched) for n, _ in issues)
        if unsafe:
            reasons.append("links or incomplete scan")
        deferred = blocked or key in protected
        if declared and not deferred and not unsafe and (key == FUNGAL or mode == "verify"):
            changed = [n for n, value in declared.items() if sha(root / key / n) != value]
            if changed:
                reasons.append("source checksum mismatch: " + changed[0])
        routes = defaultdict(int)
        matched, unverified, missing, conflicts = [], [], [], []
        for name in paths:
            tail = split(name)[1]
            dest = destination(key, tail)
            prefix = next((v for k, v in ROUTES.get(key, {}).items() if tail.startswith(k + "/")), None)
            if key == "model-cache":
                prefix = "models/pretrained"
            if not prefix:
                prefix = targets[1] if tail.startswith("outputs/") else targets[0]
                if prefix == targets[1] and dest.startswith(prefix + "/outputs/"):
                    prefix += "/outputs"
            routes[prefix] += files[name].st_size
            if (len(assignments[dest]) > 1 or dest in dirs or
                    any(str(p).replace("\\", "/") in files for p in Path(dest).parents)):
                conflicts.append(dest)
            elif dest not in files:
                missing.append(dest)
            elif files[name].st_size != files[dest].st_size:
                conflicts.append(dest)
            elif deferred or unsafe or (key != FUNGAL and mode != "verify"):
                unverified.append(dest)
            elif same_file_data(root, name, dest, files):
                matched.append(name)
            else:
                conflicts.append(dest)
        if conflicts:
            reasons.append("{} collisions or differences, e.g. {}".format(len(conflicts), conflicts[0]))
        if unverified:
            reasons.append("{} unchecked existing files".format(len(unverified)))
        if missing and (matched or unverified or any(t in dirs for t in targets)):
            reasons.append("partial destination, e.g. " + missing[0])
        if deferred:
            status = "DEFER"
        elif reasons:
            status = "REVIEW"
        elif matched and not missing:
            status = "COPY VERIFIED"
        else:
            status = "PROPOSED"
        print("\n{}  {}  {}".format(status, key, " | ".join(reasons)))
        for prefix, count in sorted(routes.items()):
            print("   ->", prefix + "/", size(count))
        if matched or unverified or conflicts or mode == "verify":
            print("   {} matched, {} unchecked, {} conflicts, {} absent".format(
                len(matched), len(unverified), len(conflicts), len(missing)))
        if status == "COPY VERIFIED":
            potential += sum(files[n].st_size for n in matched if files[n].st_nlink == 1)
        if mode == "verify" and status != "COPY VERIFIED":
            failed = True
    print("\nVerified duplicate candidates (logical size, excluding hard links):", size(potential))
    compare_caches(root, files, deep, protected, blocked)
    print("\nNo changes made. Proposals need review. Scheduler visibility and script references are incomplete.")
    return 2 if failed or (mode == "verify" and (issues or not assignments)) else 0


# Only the two reviewed standalone packages may be renamed. The third already has
# a central copy. Never interpret a route from the general report as permission.
MOVES = ("coupled-mamba-newton", "selective-correction")
FIRST = MOVES + (FUNGAL,)
RECORD = "archive/migrations/first-pass.json"
VERIFIER = "verify-fungal-gates.zip"
ZIP_SHA = "2339eb8bf564b899d41e806285f8098fdd6eb59a8749b212c2b0ceffc416b5f5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def guard(root, account, needs):
    rows = queue(account)
    protected, unresolved = protections(root, rows, needs)
    require(not unresolved, "Unresolved Slurm jobs: " + str(unresolved))
    for key in FIRST:
        require(key not in protected, "Job dependency: {} {}".format(key, protected.get(key)))
    for job, _, _, _, _, cwd, command in rows:
        require(VERIFIER not in cwd + command, "Verifier in use by " + job)


def check_path(root, path):
    """Check each existing component, including dangling links and mount boundaries."""
    device = root.stat().st_dev
    current = root
    for part in path.relative_to(root).parts:
        require(part != "..", "Outside project")
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            break
        require(not stat.S_ISLNK(info.st_mode) and info.st_dev == device,
                "Link or filesystem boundary: " + str(current))
        if current != path:
            require(stat.S_ISDIR(info.st_mode), "Unexpected parent: " + str(current))


def tree(root, folder):
    check_path(root, folder)
    if not folder.exists():
        return None
    require(folder.is_dir(), "Expected directory: " + str(folder))
    files, dirs, issues = inventory(folder)
    require(not issues, "Unsafe or incomplete inventory: " + str(issues[:3]))
    hashes = {}
    for name, info in files.items():
        path = folder / name
        require(info.st_nlink == 1, "Unexpected hard link: " + str(path))
        hashes[name] = sha(path)
        after = path.lstat()
        require(os.path.samestat(info, after) and info.st_mtime_ns == after.st_mtime_ns
                and info.st_size == after.st_size, "Changed during hashing: " + str(path))
    # Preserve empty directories as well as files. A null value denotes a directory.
    hashes.update({name: None for name in dirs})
    return hashes


def components(data):
    code, outputs = {}, {}
    for name, value in data.items():
        if name.startswith("outputs/"):
            outputs[name[8:]] = value
        elif name != "outputs":
            code[name] = value
    return code, outputs


def targets(root, key):
    return root / key, root / "execution" / NAMES[key], root / "results" / NAMES[key]


def first_inventory(root):
    entries = {}
    for key in FIRST:
        src, code, results = targets(root, key)
        data = tree(root, src)
        require(data and "outputs" in data and data["outputs"] is None, "Missing outputs: " + key)
        files = {key + "/" + n for n, v in data.items() if v is not None}
        declared = manifest(root, files, key)
        require(declared and all(data.get(n) == h for n, h in declared.items()),
                "Missing or changed prepared sources: " + key)
        if key == "selective-correction":
            require((src / "workspace.txt").read_text().strip() == key, "Wrong workspace identity")
        for name in data:
            require(not set(Path(name).parts).intersection(
                {"embeddings", "extension_embeddings", "token_caches", "pair_entities", "gtex_caches"}),
                "Unexpected cache in " + key + "/" + name)
        if key in MOVES:
            for path in (code, results):
                check_path(root, path)
                require(not path.exists(), "Destination exists without migration record: " + str(path))
        else:
            require((tree(root, code), tree(root, results)) == components(data),
                    "Fungal copies differ. Keep both for review.")
        entries[key] = data
    return {"version": 1, "root": str(root), "created": datetime.now(timezone.utc).isoformat(),
            "destinations": {k: NAMES[k] for k in FIRST}, "entries": entries}


def inspect_pass(root, record, final=False):
    """The immutable inventory and the two directory locations determine recovery state."""
    require(record["version"] == 1 and record["root"] == str(root)
            and record["destinations"] == {k: NAMES[k] for k in FIRST}
            and set(record["entries"]) == set(FIRST), "Wrong migration record")
    states = {}
    for key in FIRST:
        src, code, results = targets(root, key)
        original = record["entries"][key]
        expected_code, expected_results = components(original)
        old, new, saved = (tree(root, p) for p in (src, code, results))
        if key == FUNGAL:
            require(new == expected_code and saved == expected_results, "Fungal destination mismatch")
            require(old is None or all(n in original and original[n] == h for n, h in old.items()),
                    "Changed fungal source. Cleanup blocked.")
            state = "retired" if old is None else "verified copy" if old == original else "partial cleanup"
        elif old == original and new is None and saved is None:
            state = "ready"
        elif old == expected_code and new is None and saved == expected_results:
            state = "results moved"
        elif old is None and new == expected_code and saved == expected_results:
            state = "verified"
        else:
            raise ValueError("Unexpected paths or checksum mismatch: " + key)
        print(key, state, "|", sum(v is not None for v in original.values()), "files")
        if final and key in MOVES:
            require(state == "verified", "Incomplete move. Run resume.")
        states[key] = state
    return states


@contextmanager
def migration_lock(root):
    """Advisory lock shared by all invocations. The OS releases it after interruption."""
    path = root / RECORD
    check_path(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    check_path(root, lock)
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_record(path, record):
    # Publish a complete inventory without replacing a prior migration.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(f.name, path)
    finally:
        Path(f.name).unlink()


def move_dir(root, source, dest):
    check_path(root, source)
    check_path(root, dest)
    require(source.is_dir() and not dest.exists(), "Refusing conflicting move: " + str(dest))
    # Directory renames never copy across filesystems. Only reviewed fixed paths reach here.
    source.rename(dest)


def retire_fungal(root, record):
    """Only remove individually verified copies. Never recursively delete a directory."""
    src, code, results = targets(root, FUNGAL)
    current = tree(root, src)
    if current is None:
        return
    known = record["entries"][FUNGAL]
    for name, value in current.items():
        require(name in known and value == known[name], "Unexpected duplicate: " + name)
        if value is None:
            continue
        left, right = src / name, root / destination(FUNGAL, name)
        for path in (left, right):
            check_path(root, path)
            require(path.is_file() and sha(path) == value, "Changed file: " + str(path))
        left.unlink()
    for name in sorted(current, key=lambda n: n.count("/"), reverse=True):
        if current[name] is None:
            (src / name).rmdir()
    src.rmdir()


def first_pass(root, action, account):
    require(root.name == "multi-modal-fusion", "Expected the multi-modal-fusion project root")
    path = root / RECORD
    check_path(root, path)
    files, _, issues = inventory(root)
    require(not issues, "Review links or unreadable paths before migration: " + str(issues[:3]))
    needs, evidence = discover(root, files)
    readers = [(name, dep) for name, dep in evidence if dep in FIRST]
    require(not readers, "Review possible readers: " + str(readers[:5]))
    guard(root, account, needs)
    if path.exists():
        record = json.loads(path.read_bytes())
    else:
        require(action in ("check", "apply"), "No recorded first pass. Use check first.")
        record = first_inventory(root)
    states = inspect_pass(root, record, final=action in ("verify-pass", "cleanup"))
    if action in ("check", "verify-pass"):
        print("Read only. No changes made.")
        return
    if not path.exists():
        guard(root, account, needs)
        save_record(path, record)
    print("Inventory:", path)
    if action == "cleanup":
        verifier = root / VERIFIER
        check_path(root, verifier)
        if verifier.exists():
            require(verifier.is_file() and sha(verifier) == ZIP_SHA, "Unrecognized verification ZIP")
        guard(root, account, needs)
        retire_fungal(root, record)
        inspect_pass(root, record, final=True)
        if verifier.exists():
            guard(root, account, needs)
            check_path(root, verifier)
            require(sha(verifier) == ZIP_SHA, "Changed verification ZIP")
            verifier.unlink()
        print("Verified duplicate cleanup complete.")
        return
    require(action in ("apply", "resume"), "Unsupported action")
    for key in MOVES:
        src, code, results = targets(root, key)
        if states[key] == "verified":
            continue
        original = record["entries"][key]
        if states[key] == "ready":
            require(tree(root, src) == original, "Source changed: " + key)
            guard(root, account, needs)
            move_dir(root, src / "outputs", results)
        expected_code, expected_results = components(original)
        require(tree(root, results) == expected_results and tree(root, src) == expected_code,
                "Interrupted or changed workspace: " + key)
        guard(root, account, needs)
        move_dir(root, src, code)
    inspect_pass(root, record, final=True)
    print("Verified both moves. Cleanup is a separate command.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "plan", "verify", "check", "apply",
                                            "resume", "verify-pass", "cleanup"])
    parser.add_argument("--first-pass", action="store_true", help="Confirm the fixed three-workspace scope")
    parser.add_argument("--root", type=Path, default=Path.home() / "multi-modal-fusion")
    parser.add_argument("--account", default="igaribay")
    parser.add_argument("--hash-caches", action="store_true", help="Also compare matching cache groups by SHA-256")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if not root.is_dir() or root == Path.home().resolve() or root == Path(root.anchor):
        parser.error("Specify the project directory")
    if args.command in ("audit", "plan", "verify"):
        return report(root, args.command, args.account, args.hash_caches)
    if args.command in ("check", "verify-pass"):
        return first_pass(root, args.command, args.account)
    if not args.first_pass or root != (Path.home() / "multi-modal-fusion").resolve() or args.account != "igaribay":
        parser.error("Changes require --first-pass and the default project and account.")
    with migration_lock(root):
        return first_pass(root, args.command, args.account)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit("Incomplete audit: " + str(exc))
