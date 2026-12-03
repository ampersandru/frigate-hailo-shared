#!/usr/bin/env python3
"""Download bird-domain calibration images (Wikimedia Commons) -> 224x224 RGB uint8 npz.
Calibration must match what Frigate feeds the classifier: bird crops resized to 224."""
import io, json, subprocess, urllib.parse, sys
from PIL import Image
import numpy as np

UA = "hermes-bird-calib/1.0 (homelab build)"

def http_get(url, binary=False):
    out = subprocess.run(["curl", "-s", "-L", "-A", UA, url], capture_output=True, timeout=40).stdout
    return out

def api(params):
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return json.loads(http_get(url).decode("utf-8", "replace"))

def search_images(query, n):
    data = api({"action": "query", "format": "json", "generator": "search", "gsrsearch": f"filetype:bitmap {query}",
                "gsrlimit": str(n), "gsrnamespace": "6", "prop": "imageinfo",
                "iiprop": "url|size|mime", "iiurlwidth": "400"})
    out = []
    for p in data.get("query", {}).get("pages", {}).values():
        ii = p.get("imageinfo", [{}])[0]
        u = ii.get("thumburl") or ii.get("url")
        if u and ii.get("mime", "").startswith("image/") and ii.get("width", 0) >= 100:
            out.append(u)
    return out

def fetch_resize(url, size=224):
    try:
        raw = http_get(url)
        if not raw:
            return None
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if min(im.size) < 32:
            return None
        im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    except Exception as e:
        print("  skip", url, str(e)[:60])
        return None

queries = ["American robin perched", "cardinal bird", "blue jay bird", "sparrow bird",
           "hawk raptor", "duck waterfowl", "heron wading bird", "finch bird",
           "woodpecker bird", "gull seabird", "owl bird", "turkey vulture"]
seen = set(); imgs = []
for q in queries:
    for u in search_images(q, 30):
        if u in seen:
            continue
        seen.add(u)
        a = fetch_resize(u)
        if a is not None:
            imgs.append(a)
        if len(imgs) >= 200:
            break
    print(f"after '{q}': {len(imgs)}")
    if len(imgs) >= 200:
        break

imgs = np.stack(imgs)
np.save("calib_birds.npy", imgs)
print("SAVED calib_birds.npy", imgs.shape, imgs.dtype)
