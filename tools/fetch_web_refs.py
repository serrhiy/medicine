"""Openly licensed reference photos (Wikimedia Commons) for exam-list items that have no image in the atlases
or the workbooks.

    python tools/fetch_web_refs.py            # download the reviewed list atlas/resources/web_refs.json
                                              #   -> data/raw/web_refs/*.jpg + manifest.json
    python tools/fetch_web_refs.py --search   # search candidates for ITEMS -> data/raw/web_refs_candidates/
                                              #   (review them by eye, copy the good ones into web_refs.json)

These are reference images, not evaluation data (that is data/external).  `python -m atlas.ingest` /
`python -m atlas.enrich` add them to the catalog with their source and license.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_external import fetch, search  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "web_refs"
CANDIDATES = ROOT / "data" / "raw" / "web_refs_candidates"
REVIEWED = ROOT / "atlas" / "resources" / "web_refs.json"
PER_ITEM = 4

# exam number -> (kind, Commons search query)
ITEMS: dict[int, tuple[str, str]] = {
    53: ("macro", "cor pulmonale"),
    82: ("micro", "myocardial infarction granulation tissue histology"),
    88: ("micro", "healed myocardial infarction"),
    114: ("micro", "asthma histopathology"),
    115: ("micro", "Curschmann spirals"),
    119: ("micro", "organizing pneumonia histology"),
    122: ("micro", "squamous cell carcinoma lung histology"),
    136: ("micro", "Barrett esophagus histology"),
    140: ("macro", "acute gastric ulcer"),
    142: ("macro", "perforated gastric ulcer"),
    158: ("macro", "acute liver failure necrosis liver"),
    159: ("macro", "cirrhosis liver gross"),
    176: ("micro", "hepatocellular carcinoma histology"),
    177: ("micro", "cholangiocarcinoma histology"),
    178: ("micro", "chronic cholecystitis"),
    181: ("micro", "chronic pancreatitis histopathology"),
    182: ("micro", "pancreatic adenocarcinoma histology"),
    193: ("micro", "acute tubular necrosis"),
    195: ("micro", "nephrosclerosis"),
    197: ("macro", "renal cyst gross"),
    198: ("macro", "polycystic kidney disease gross"),
    199: ("macro", "autosomal recessive polycystic kidney"),
    201: ("micro", "chromophobe renal cell carcinoma"),
    222: ("micro", "clear cell renal cell carcinoma"),
    223: ("micro", "papillary renal cell carcinoma histology"),
    227: ("micro", "appendiceal endometriosis"),
    229: ("micro", "choriocarcinoma"),
    230: ("macro", "ectopic pregnancy fallopian tube"),
    243: ("micro", "cervical squamous cell carcinoma histology"),
    246: ("macro", "omental metastases ovarian carcinoma"),
    256: ("micro", "prostate adenocarcinoma histology"),
    259: ("micro", "insulitis type 1 diabetes islet"),
    280: ("micro", "chronic osteomyelitis"),
    281: ("macro", "involucrum osteomyelitis"),
    285: ("micro", "polymyositis"),
    286: ("micro", "dermatomyositis histopathology"),
    314: ("macro", "shigellosis colon"),
    317: ("micro", "septic emboli"),
    324: ("macro", "renal tuberculosis kidney"),
    333: ("micro", "adenovirus pneumonia"),
    334: ("micro", "Negri bodies rabies"),
    335: ("macro", "chickenpox rash"),
    336: ("macro", "Koplik spots"),
    337: ("macro", "mumps parotitis"),
    338: ("micro", "poliomyelitis histopathology"),
    347: ("macro", "diphtheria"),
}

def download_reviewed() -> int:
    """Fetch every file of the reviewed list (re-using a candidate already on disk)."""
    OUT.mkdir(parents=True, exist_ok=True)
    reviewed = json.loads(REVIEWED.read_text(encoding="utf-8"))
    cands = {}
    if (CANDIDATES / "manifest.json").exists():
        cands = {m["url"]: CANDIDATES / m["file"] for m in json.loads((CANDIDATES / "manifest.json").read_text())}
    manifest, failed = [], 0
    for k, rec in enumerate(reviewed):
        fn = f"{rec['exam']:03d}_{k:03d}.jpg"
        dst = OUT / fn
        if not dst.exists():
            try:
                if rec["url"] in cands and cands[rec["url"]].exists():
                    dst.write_bytes(cands[rec["url"]].read_bytes())
                else:
                    time.sleep(1.5)
                    fetch(rec["url"]).convert("RGB").save(dst, quality=92)
            except Exception as exc:  # noqa: BLE001
                print("failed", rec["file_title"], exc, file=sys.stderr)
                failed += 1
                continue
        manifest.append({**rec, "file": fn})
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(manifest)} reference photos in {OUT}" + (f", {failed} failed (run again)" if failed else ""))
    return 1 if failed else 0


def search_candidates() -> int:
    out = CANDIDATES
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else []
    have = {m["file"] for m in manifest}
    searched = {m["exam"] for m in manifest}
    for n, (kind, q) in ITEMS.items():
        if n in searched:
            continue
        hits = []
        for attempt in range(4):  # CirrusSearch often answers "too busy"
            try:
                hits = search(q, PER_ITEM, width=960)  # a standard thumbnail size: others are rate limited hard
            except Exception as exc:  # noqa: BLE001
                print("search failed", n, exc, file=sys.stderr)
            if hits:
                break
            time.sleep(30 * (attempt + 1))
        k = 0
        for hit in hits:
            fn = f"{n:03d}_{k}.jpg"
            k += 1
            if fn in have:
                continue
            time.sleep(1.5)  # be polite to upload.wikimedia.org
            try:
                im = fetch(hit["url"])
            except Exception as exc:  # noqa: BLE001
                print("skip", hit["title"], exc, file=sys.stderr)
                continue
            im.convert("RGB").save(out / fn, quality=92)
            manifest.append({"file": fn, "exam": n, "kind": kind, "query": q, "file_title": hit["title"],
                             "url": hit["url"], "license": hit["license"], "page": hit["page"]})
            mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(n, q, k, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return search_candidates() if "--search" in args else download_reviewed()


if __name__ == "__main__":
    raise SystemExit(main())
