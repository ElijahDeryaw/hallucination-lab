"""Open-archive connectors. Every search returns dicts:
{source, title, thumb, full, license, credit, page}
Only public-domain / CC0 results are kept where the archive tells us the licence."""
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
import zipfile

UA = {"User-Agent": "hallucination-lab/1.0"}
quote = urllib.parse.quote


def get(url, timeout=90, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(3 * (attempt + 1))


def get_json(url):
    return json.loads(get(url))


def item(source, title, thumb, full, license, page, credit=""):
    return dict(source=source, title=str(title or "untitled")[:140], thumb=thumb, full=full,
                license=license, page=page, credit=credit)


# ---------------------------------------------------------------- still images
def cleveland(q, n):
    d = get_json(f"https://openaccess-api.clevelandart.org/api/artworks/?q={quote(q)}&cc0=1&has_image=1&limit={n}")
    out = []
    for a in d["data"]:
        im = a.get("images") or {}
        if "web" in im:
            out.append(item("cleveland", a["title"], im["web"]["url"], (im.get("print") or im["web"])["url"],
                            "CC0", a.get("url"), "Cleveland Museum of Art"))
    return out


def wellcome(q, n):
    d = get_json(f"https://api.wellcomecollection.org/catalogue/v2/images?query={quote(q)}&pageSize={max(n * 3, 10)}")
    out = []
    for r in d["results"]:
        loc = r["locations"][0]
        lic = (loc.get("license") or {}).get("id", "")
        if lic not in ("pdm", "cc0"):
            continue
        base = loc["url"].replace("/info.json", "")
        out.append(item("wellcome", r.get("source", {}).get("title"), base + "/full/!500,500/0/default.jpg",
                        base + "/full/!2000,2000/0/default.jpg", lic.upper(),
                        "https://wellcomecollection.org/works/" + r.get("source", {}).get("id", ""),
                        "Wellcome Collection"))
    return out[:n]


def commons(q, n):
    url = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6"
           f"&gsrsearch={quote(q)}&gsrlimit={n * 3}&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=1280&maxlag=5")
    for attempt in range(3):
        d = get_json(url)
        if "error" not in d:
            break
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(d["error"].get("code", "commons error"))
    out = []
    for p in sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)):
        ii = (p.get("imageinfo") or [{}])[0]
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        if "public domain" in lic.lower() or lic.upper().startswith("CC0"):
            out.append(item("commons", p["title"].removeprefix("File:"), ii.get("thumburl"), ii.get("thumburl"),
                            lic, ii.get("descriptionurl"), "Wikimedia Commons"))
    return out[:n]


def openverse(q, n):
    d = get_json(f"https://api.openverse.org/v1/images/?q={quote(q)}&license=cc0,pdm&page_size={min(n, 20)}")
    return [item("openverse", r.get("title"), r.get("thumbnail") or r["url"], r["url"], r["license"].upper(),
                 r.get("foreign_landing_url"), r.get("creator") or "") for r in d["results"]]


def smithsonian(q, n):
    key = os.environ.get("SMITHSONIAN_API_KEY", "DEMO_KEY")   # DEMO_KEY is heavily rate limited
    d = get_json("https://api.si.edu/openaccess/api/v1.0/search?q="
                 f"{quote(q + ' AND online_media_type:Images')}&rows={n * 4}&api_key={key}")
    out = []
    for r in d["response"]["rows"]:
        media = r.get("content", {}).get("descriptiveNonRepeating", {}).get("online_media", {}).get("media", [])
        for m in media[:1]:
            if m.get("usage", {}).get("access") != "CC0" or not m.get("content"):
                continue
            url = m["content"]
            sep = "&" if "?" in url else "?"
            out.append(item("smithsonian", r.get("title"), url + sep + "max=500", url + sep + "max=2000",
                            "CC0", r.get("content", {}).get("descriptiveNonRepeating", {}).get("record_link"),
                            "Smithsonian Open Access"))
    return out[:n]


IMAGE_SOURCES = dict(cleveland=cleveland, wellcome=wellcome, commons=commons,
                     openverse=openverse, smithsonian=smithsonian)


# ---------------------------------------------------------------- old picture books (archive.org)
def ia_search(q, n, fields="identifier,title,date"):
    fl = "".join(f"&fl[]={f}" for f in fields.split(","))
    return get_json(f"https://archive.org/advancedsearch.php?q={quote(q)}{fl}&rows={n}&sort[]=downloads+desc&output=json")["response"]["docs"]


def books(q, n=12):
    """Illustrated books old enough to be US public domain."""
    query = (f'mediatype:texts AND date:[1800-01-01 TO 1930-12-31] AND ({q}) AND '
             'subject:("children\'s literature" OR "picture books" OR "children\'s stories" OR '
             '"fairy tales" OR "nursery rhymes" OR "natural history" OR "toy and movable books")')
    return ia_search(query, n)


def page_url(identifier, n, width):
    return f"https://archive.org/download/{quote(identifier)}/page/n{n}_w{width}.jpg"


# ---------------------------------------------------------------- old film (Prelinger archive)
def films(q, n=10):
    return ia_search(f"collection:prelinger AND ({q})", n)


def film_file(identifier):
    files = get_json("https://archive.org/metadata/" + quote(identifier))["files"]
    mp4 = [f for f in files if f["name"].lower().endswith(".mp4")]
    if not mp4:
        raise RuntimeError("no mp4 in " + identifier)
    best = min(mp4, key=lambda f: int(f.get("size", 10**12)))
    return f"https://archive.org/download/{quote(identifier)}/{quote(best['name'])}", int(best.get("size", 0))


# ---------------------------------------------------------------- CC0 surface scans
def textures(q, n=10):
    d = get_json(f"https://ambientcg.com/api/v2/full_json?type=Material&q={quote(q)}&limit={n}")
    return [a["assetId"] for a in d["foundAssets"]]


def texture_color(asset_id):
    """Return the bytes of the colour map of an ambientCG material."""
    if not re.fullmatch(r"[A-Za-z0-9]+", asset_id):
        raise ValueError("bad asset id")
    z = zipfile.ZipFile(io.BytesIO(get(f"https://ambientcg.com/get?file={asset_id}_1K-JPG.zip", timeout=300)))
    name = next(x for x in z.namelist() if x.endswith("_Color.jpg"))
    return z.read(name)
