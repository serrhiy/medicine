"""Download a small external evaluation set from Wikimedia Commons (CC-licensed images).

positives: photos of specimens that ARE in the catalog, but from other sources (other textbooks,
           Wikipedia) -> data/external/<n>.jpg + data/external/manifest.json (kind, title, query, url, license)
negatives: pathology that is NOT in the catalog -> data/negatives/commons/

Each downloaded image was reviewed by eye afterwards; rejected files are listed in REJECT and removed.
Run:  python tools/fetch_external.py
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
UA = "atlas-eval/0.1 (offline evaluation script; python-urllib)"
API = "https://commons.wikimedia.org/w/api.php"

# (kind, catalog title prefix, Commons search query)
POSITIVES = [
    ("macro", "«Мускатна» печінка", "nutmeg liver"),
    ("macro", "Стеатоз печінки", "fatty liver gross"),
    ("macro", "Ішемічний інфаркт селезінки", "splenic infarct"),
    ("macro", "Атеросклероз аорти", "atherosclerosis aorta"),
    ("macro", "Міліарний туберкульоз легень", "miliary tuberculosis lung"),
    ("macro", "Гідронефроз", "hydronephrosis kidney"),
    ("macro", "Тератома яєчника", "dermoid cyst ovary"),
    ("macro", "Міхуровий занос", "hydatidiform mole"),
    ("macro", "Цироз печінки", "cirrhosis liver gross"),
    ("macro", "Емфізема легень", "emphysema gross"),
    ("macro", "Гострий гнійний менінгіт", "meningitis gross pathology"),
    ("macro", "Хвороба Крона", "Crohn's disease gross"),
    ("macro", "Фіброміома матки", "uterine leiomyoma"),
    ("macro", "Ішемічний інфаркт головного мозку", "cerebral infarct"),
    ("macro", "Скарлатина", "strawberry tongue"),
    ("macro", "Саркома Капоші", "Kaposi sarcoma"),
    ("macro", "Гангрена тонкої кишки", "bowel infarction"),
    ("macro", "Хронічна виразка шлунка", "gastric ulcer gross"),
    ("macro", "Ревматичний мітральний стеноз", "mitral stenosis"),
    ("macro", "Гемотампонада перикарду", "hemopericardium"),
    ("micro", "Стеатоз печінки", "steatosis histopathology"),
    ("micro", "Амілоїдоз нирок", "amyloid congo red"),
    ("micro", "Туберкульозна гранульома", "tuberculosis granuloma"),
    ("micro", "Гранульома при саркоїдозі", "sarcoidosis granuloma"),
    ("micro", "Тільця Малорі", "Mallory body"),
    ("micro", "Лімфома Ходжкіна", "Reed-Sternberg cell"),
    ("micro", "Лімфома Беркіта", "Burkitt lymphoma"),
    ("micro", "Семінома яєчка", "seminoma"),
    ("micro", "Аденокарцинома товстої кишки", "colorectal adenocarcinoma"),
    ("micro", "Базаліома", "basal cell carcinoma histopathology"),
    ("micro", "Плоскоклітинний рак із зроговінням", "keratin pearl"),
    ("micro", "Фіброаденома грудної залози", "fibroadenoma"),
    ("micro", "Шванома", "schwannoma"),
    ("micro", "Гліобластома", "glioblastoma histopathology"),
    ("micro", "Тромб стегнової артерії", "lines of Zahn"),
    ("micro", "Гострий інфаркт міокарда", "myocardial infarction histopathology"),
    ("micro", "Перснеподібноклітинний рак шлунку", "signet ring cell carcinoma"),
    ("micro", "Цитомегаловірусна пневмонія", "cytomegalovirus inclusion"),
    ("micro", "Вузлики Кімельстил", "Kimmelstiel-Wilson"),
    ("micro", "Ревматична гранульома Ашоффа-Талалаєва", "Aschoff body"),
    ("micro", "Кавернозна гемангіома печінки", "cavernous hemangioma liver"),
    ("micro", "Меланома шкіри", "melanoma histopathology"),
    ("micro", "Хронічний атрофічний гастрит", "Helicobacter gastritis"),
    ("micro", "Лобарна пневмонія", "lobar pneumonia"),
    ("micro", "Апоптоз гепатоцитів печінки", "Councilman body"),
    ("micro", "Цироз печінки", "cirrhosis trichrome"),
]

NEGATIVES = [
    "papillary thyroid carcinoma",
    "pheochromocytoma",
    "Wilms tumor",
    "meningioma histopathology",
    "chondrosarcoma",
    "oncocytoma",
    "neuroblastoma histology",
    "normal kidney histology",
    "normal lung histology",
    "normal liver histology",
    "polycystic kidney disease gross",
    "aortic dissection gross pathology",
    "subdural hematoma",
    "pancreatic cancer gross",
    "diverticulosis",
    "thyroid gross pathology",
    "endometrioma",
    "osteochondroma gross",
]

PER_QUERY = 3

# reviewed by eye after download (diagrams, unrelated photos, wrong organ, wrong magnification...)
REJECT: set[str] = {
    'File:Atherosclerosis of aorta micro.jpg',
    'File:Blausen 0164 CardiacTamponade 02.png',
    'File:Blausen 0648 MitralValveStenosis-ar.png',
    'File:Burkitt lymphoma, touch prep, Wright stain.jpg',
    'File:CT image of atherosclerosis of the abdominal aorta.png',
    'File:CVS Mitral Stenosis Hammer KumarandClarke.png',
    'File:Congestive hepatopathy intermed mag.jpg',
    'File:Cytomegalovirus 01.jpg',
    'File:Cytomegalovirus infection.jpg',
    'File:Dermoid cyst.jpg',
    'File:Helicobacter gastritis 2.jpg',
    'File:Helicobacter-Gastritis 15.jpg',
    'File:Histopathology of a lacunar cerebral infarct.jpg',
    'File:Histopathology of cerebral vascular edema.jpg',
    'File:Histopathology of ovarian dermoid cyst.jpg',
    'File:Hodgkin Lymphoma Reed-Sternberg Cell on FNA (45240026874).jpg',
    'File:Kaposis sarcoma 01.jpg',
    'File:MRI perfusion in cerebral ischemia - (A) Improved collateral supply (B) Post-reperfusion hyperperfusion (C) Persistent hypoperfusion.jpg',
    'File:Malignant Burkitt’s lymphoma, a non-Hodgkin’s lymphoma (NHL) 064 lores.jpg',
    'File:Multinodular Retrosternal Thyroid Gland.JPG',
    'File:Nutmeg liver Wellcome L0062835.jpg',
    'File:Pool, Mallory Park - geograph.org.uk - 3564691.jpg',
    'File:Prussian blue stain of chronic alcoholic cirrhosis without iron overload.jpg',
    'File:Schwannoma Histopathology S100.jpg',
    'File:Schwannoma.jpg',
    'File:Thrombus histopathology.jpg',
    'File:Thyroid gland tumour.jpg',
    'File:Tongue of a boy in a state of acute glossitis Wellcome L0062735.jpg',
    'File:Trichromatic Color MRI of ovarian cysts.jpg',
    'File:Ultrasound image of right kidney hydronephrosis with colour doppler.png',
    'File:Ultrasound of right kidney moderate hydronephrosis.jpg',
}


def _get(url: str, timeout: int = 60) -> bytes:
    """GET with polite retries on HTTP 429/503 (Wikimedia rate limits)."""
    delay = 5.0
    for _ in range(8):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503):
                raise
            wait = min(float(exc.headers.get("Retry-After") or delay), 120.0)
            print(f"  rate limited, waiting {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"giving up on {url}")


def api(params: dict) -> dict:
    q = urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(6):
        d = json.loads(_get(f"{API}?{q}", 30))
        if "error" not in d:
            return d
        print(f"  api error {d['error'].get('code')}, retrying", file=sys.stderr)
        time.sleep(10 * (attempt + 1))
    return {}


def search(query: str, n: int, width: int = 1000) -> list[dict]:
    d = api({
        "action": "query", "generator": "search", "gsrsearch": f"filetype:bitmap {query}", "gsrnamespace": 6,
        "gsrlimit": n * 5, "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": width,
    })
    pages = sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") not in ("image/jpeg", "image/png") or ii.get("width", 0) < 250:
            continue
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        out.append({"title": p["title"], "url": ii.get("thumburl") or ii["url"], "license": lic,
                    "page": ii.get("descriptionurl", "")})
        if len(out) >= n:
            break
    return out


def fetch(url: str) -> Image.Image:
    im = Image.open(io.BytesIO(_get(url)))
    im.load()
    return im.convert("RGB")


def main() -> int:
    ext = ROOT / "data" / "external"
    neg = ROOT / "data" / "negatives" / "commons"
    ext.mkdir(parents=True, exist_ok=True)
    neg.mkdir(parents=True, exist_ok=True)
    manifest = []
    seen: set[str] = set()
    for i, (kind, title, query) in enumerate(POSITIVES):
        for j, hit in enumerate(search(query, PER_QUERY)):
            if hit["title"] in seen or hit["title"] in REJECT:
                continue
            seen.add(hit["title"])
            fn = f"p{i:02d}_{j}.jpg"
            if (ext / fn).exists():
                manifest.append({"file": fn, "kind": kind, "title": title, "query": query, "file_title": hit["title"], "url": hit["url"], "license": hit["license"], "page": hit["page"]})
                continue
            try:
                im = fetch(hit["url"])
            except Exception as exc:
                print("skip", hit["title"], exc, file=sys.stderr)
                continue
            im.thumbnail((1200, 1200))
            im.save(ext / fn, quality=92)
            manifest.append({"file": fn, "kind": kind, "title": title, "query": query, "file_title": hit["title"], "url": hit["url"], "license": hit["license"], "page": hit["page"]})
            time.sleep(1.5)
        print(f"{kind} {title}: {sum(1 for m in manifest if m['title'] == title and m['kind'] == kind)}")
    neg_manifest = []
    for i, query in enumerate(NEGATIVES):
        for j, hit in enumerate(search(query, PER_QUERY)):
            if hit["title"] in seen or hit["title"] in REJECT:
                continue
            seen.add(hit["title"])
            fn = f"n{i:02d}_{j}.jpg"
            if (neg / fn).exists():
                neg_manifest.append({"file": fn, "query": query, "file_title": hit["title"], "url": hit["url"], "license": hit["license"], "page": hit["page"]})
                continue
            try:
                im = fetch(hit["url"])
            except Exception as exc:
                print("skip", hit["title"], exc, file=sys.stderr)
                continue
            im.thumbnail((1200, 1200))
            im.save(neg / fn, quality=92)
            neg_manifest.append({"file": fn, "query": query, "file_title": hit["title"], "url": hit["url"], "license": hit["license"], "page": hit["page"]})
            time.sleep(1.5)
    (ext / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    (neg / "manifest.json").write_text(json.dumps(neg_manifest, ensure_ascii=False, indent=1))
    print(f"positives: {len(manifest)}  negatives: {len(neg_manifest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
