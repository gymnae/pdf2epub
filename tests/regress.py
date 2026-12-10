"""Regression check for the PDF -> Markdown structure step, over the app's library.

Every converted PDF in the library is a test case: marker's JSON and the PDF are
already there. Approved snapshots of what structure.convert made of each one are
kept in <library>/.regress/<hash>/, next to the documents, so the corpus grows
with every upload. `run` converts every document again with the code at hand
and shows what changed, so a rule added for one PDF cannot quietly break
another. Documents uploaded since the last run show up as NEW: review their
output, fix what is wrong, then accept them.

The snapshots are a baseline, not ground truth: accept a change when the new
output is better.

    python tests/regress.py run [CASE...] [--full]
    python tests/regress.py accept CASE... | --new | --all
    python tests/regress.py skip CASE...        # leave a document out (unskip to undo)
    python tests/regress.py list

CASE is a document's hash (a prefix will do) or its PDF's file name in part.
Run it in the app's image with the library mounted, against a checkout:

    docker run --rm --volumes-from pdf-to-epub-gpu -v <checkout>:/src -w /src \\
        --entrypoint /venv/bin/python ghcr.io/gymnae/pdf2epub tests/regress.py run
"""
import argparse
import difflib
import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # the checkout's code, not the copy baked into the image
LIBRARY = os.environ.get("LIBRARY_DIR", "/app/library")
SNAPSHOTS = os.path.join(LIBRARY, ".regress")


class Case:
    def __init__(self, h):
        self.hash = h
        self.dir = os.path.join(LIBRARY, h)
        self.snap = os.path.join(SNAPSHOTS, h)
        jsons = [p for p in glob.glob(os.path.join(self.dir, "auto", "*", "*.json")) if not p.endswith("_meta.json")]
        pdfs = glob.glob(os.path.join(self.dir, "*.pdf"))
        self.json = jsons[0] if jsons else None
        self.pdf = pdfs[0] if pdfs else None
        self.name = os.path.basename(self.pdf or self.json or h)

    @property
    def label(self):
        name = self.name if len(self.name) <= 70 else self.name[:67] + "..."
        return f"{self.hash[:8]}  {name}"

    @property
    def skipped(self):
        return os.path.exists(os.path.join(self.snap, "skip"))

    @property
    def has_snapshot(self):
        return os.path.exists(os.path.join(self.snap, "expected.md"))


def all_cases():
    out = []
    for h in sorted(os.listdir(LIBRARY)):
        if h.startswith(".") or not os.path.isdir(os.path.join(LIBRARY, h)):
            continue
        c = Case(h)
        if c.json:   # an upload that marker never finished has nothing to test
            out.append(c)
    return sorted(out, key=lambda c: os.path.getmtime(c.dir))


def pick(names, include_skipped=False):
    cases = all_cases()
    if not names:
        return [c for c in cases if include_skipped or not c.skipped]
    chosen = []
    for n in names:
        hits = [c for c in cases if c.hash.startswith(n.lower()) or n.lower() in c.name.lower()]
        if len(hits) != 1:
            sys.exit(f"{n!r} matches {len(hits)} documents" + ("".join("\n  " + c.label for c in hits)))
        chosen.append(hits[0])
    return chosen


def convert(case):
    """Convert a case into .regress/<hash>/actual/ and return (markdown, summary)."""
    import structure
    from pdfanalysis import PdfAnalyzer
    from PIL import Image

    out = os.path.join(case.snap, "actual")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with open(case.json, encoding="utf-8") as f:
        doc = json.load(f)
    analyzer = PdfAnalyzer(case.pdf) if case.pdf else None
    try:
        md, title, stats = structure.convert(doc, analyzer, out)
    finally:
        if analyzer is not None:
            analyzer.close()
    images = {}
    for p in sorted(glob.glob(os.path.join(out, "images", "*"))):
        with Image.open(p) as im:
            images[os.path.basename(p)] = list(im.size)
    summary = {"title": title, "stats": stats, "images": images}
    with open(os.path.join(out, "output.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, sort_keys=True)
    return md, summary


def save_expected(case, md, summary):
    os.makedirs(case.snap, exist_ok=True)
    with open(os.path.join(case.snap, "expected.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(case.snap, "expected.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, sort_keys=True)
    with open(os.path.join(case.snap, "name.txt"), "w", encoding="utf-8") as f:
        f.write(case.name + "\n")


def word_diff(a, b):
    """'[-old-]{+new+}' inline markup for one changed paragraph."""
    wa, wb = a.split(" "), b.split(" ")
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op == "equal":
            seg = wa[i1:i2]
            parts.append(" ".join(seg) if len(seg) <= 12 else " ".join(seg[:6]) + " … " + " ".join(seg[-6:]))
        else:
            if i2 > i1:
                parts.append("[-" + " ".join(wa[i1:i2]) + "-]")
            if j2 > j1:
                parts.append("{+" + " ".join(wb[j1:j2]) + "+}")
    return " ".join(parts)


def show_diff(old, new, limit):
    a, b = old.split("\n"), new.split("\n")
    lines = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        lines.append(f"  @@ line {i1 + 1} → {j1 + 1}")
        olds, news = [x for x in a[i1:i2] if x.strip()], [x for x in b[j1:j2] if x.strip()]
        if op == "replace" and len(olds) == len(news):
            lines += ["  ~ " + word_diff(x, y) for x, y in zip(olds, news)]
        else:
            lines += ["  - " + x for x in olds] + ["  + " + y for y in news]
    if limit and len(lines) > limit:
        lines = lines[:limit] + [f"  … {len(lines) - limit} more lines (--full shows all)"]
    print("\n".join(lines))


def summary_changes(old, new):
    out = []
    if old.get("title") != new.get("title"):
        out.append(f"title: {old.get('title')!r} → {new.get('title')!r}")
    os_, ns = old.get("stats", {}), new.get("stats", {})
    for k in sorted(set(os_) | set(ns)):
        if os_.get(k) != ns.get(k):
            out.append(f"stat {k}: {os_.get(k)} → {ns.get(k)}")
    oi, ni = old.get("images", {}), new.get("images", {})
    for k in sorted(set(oi) | set(ni)):
        if oi.get(k) != ni.get(k):
            out.append(f"image {k}: {oi.get(k)} → {ni.get(k)}")
    return out


def cmd_run(args):
    cases = pick(args.cases)
    if not cases:
        sys.exit(f"no converted documents in {LIBRARY}")
    counts = {"ok": 0, "CHANGED": 0, "CRASH": 0, "NEW": 0}
    for case in cases:
        try:
            md, summary = convert(case)
        except Exception as e:  # noqa: BLE001 - one broken document must not hide the others
            counts["CRASH"] += 1
            print(f"CRASH    {case.label}: {type(e).__name__}: {e}")
            continue
        if not case.has_snapshot:
            counts["NEW"] += 1
            print(f"NEW      {case.label}")
            continue
        with open(os.path.join(case.snap, "expected.md"), encoding="utf-8") as f:
            old_md = f.read()
        with open(os.path.join(case.snap, "expected.json"), encoding="utf-8") as f:
            old_summary = json.load(f)
        notes = summary_changes(old_summary, summary)
        if md == old_md and not notes:
            counts["ok"] += 1
            print(f"ok       {case.label}")
            continue
        counts["CHANGED"] += 1
        print(f"CHANGED  {case.label}")
        for n in notes:
            print("  " + n)
        if md != old_md:
            show_diff(old_md, md, None if args.full else 40)
    gone = [h for h in os.listdir(SNAPSHOTS) if not os.path.isdir(os.path.join(LIBRARY, h))] \
        if os.path.isdir(SNAPSHOTS) and not args.cases else []
    for h in gone:   # deleted from the library: the snapshot is all that is left
        print(f"gone     {h[:8]}  (snapshot kept in .regress/{h}, the document was removed)")
    print("\n" + ", ".join(f"{v} {k.lower()}" for k, v in counts.items() if v or k == "ok")
          + f" of {len(cases)} documents")
    if counts["NEW"] or counts["CHANGED"]:
        print(f"Outputs: {SNAPSHOTS}/<hash>/actual/output.md. Approve with: accept <case> | --new")
    return 1 if counts["CHANGED"] or counts["CRASH"] else 0


def cmd_accept(args):
    if args.all:
        cases = pick(None)
    elif args.new:
        cases = [c for c in pick(None) if not c.has_snapshot]
    else:
        cases = pick(args.cases) if args.cases else []
    if not cases:
        sys.exit("nothing to accept: name the documents, or --new / --all")
    for case in cases:
        save_expected(case, *convert(case))
        print(f"accepted {case.label}")
    return 0


def cmd_skip(args, on=True):
    for case in pick(args.cases, include_skipped=True):
        os.makedirs(case.snap, exist_ok=True)
        flag = os.path.join(case.snap, "skip")
        if on:
            open(flag, "w").close()
        elif os.path.exists(flag):
            os.remove(flag)
        print(("skipped " if on else "unskipped ") + case.label)
    return 0


def cmd_list(args):
    for c in pick(None, include_skipped=True):
        state = "skipped" if c.skipped else "snapshot" if c.has_snapshot else "new"
        print(f"{state:9} {c.label}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="convert every document and show what changed")
    r.add_argument("cases", nargs="*")
    r.add_argument("--full", action="store_true", help="show the whole diff")
    a = sub.add_parser("accept", help="make the current output the new snapshot")
    a.add_argument("cases", nargs="*")
    a.add_argument("--new", action="store_true", help="every document without a snapshot")
    a.add_argument("--all", action="store_true")
    for name in ("skip", "unskip"):
        s = sub.add_parser(name, help=f"{name} documents (e.g. test uploads)")
        s.add_argument("cases", nargs="+")
    sub.add_parser("list", help="list the documents and their state")
    args = p.parse_args()
    if args.cmd is None:
        args = p.parse_args(["run"])
    handlers = {"run": cmd_run, "accept": cmd_accept, "list": cmd_list,
                "skip": cmd_skip, "unskip": lambda a: cmd_skip(a, on=False)}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
