"""README.dataset.txt de cada dataset do RF20-VL (baixado com o pacote oficial rf100vl) -> desc.json por dataset
({classe: "descrição. Instruções: ..."}), no formato do --desc do recursive_zoom."""
import json, re
from pathlib import Path
R = Path("data/rf20vl")
for d in sorted((R / "rf").iterdir()):
    txt = (d / "README.dataset.txt").read_text()
    body = txt.split("# Object Classes", 1)[-1]
    out = {}
    for sec in re.split(r"\n## ", "\n" + body)[1:]:
        name, rest = sec.split("\n", 1)
        desc = re.search(r"### Description\s*\n(.*?)(?=\n### |\Z)", rest, re.S)
        ins = re.search(r"### Instructions\s*\n(.*?)(?=\n### |\Z)", rest, re.S)
        clean = lambda s: re.sub(r"\s+", " ", re.sub(r"^\s*[-*]\s*", "", s, flags=re.M)).strip()
        t = clean(desc.group(1)) if desc else ""
        if ins:
            rules = [clean(x) for x in re.split(r"\n\s*[-*]\s*", "\n" + ins.group(1)) if clean(x)]
            t += " Annotation rules: " + " ".join(r if r.endswith(".") else r + "." for r in rules)
        out[name.strip()] = t.strip()
    cats = json.load(open(R / d.name / "test_coco.json"))["categories"]
    used = {a["category_id"] for a in json.load(open(R / d.name / "test_coco.json"))["annotations"]}
    names = [c["name"] for c in cats if c["id"] in used]
    key = lambda n: re.sub(r"[^a-z0-9]", "", n.lower()).rstrip("s")   # "O'Star Red" = "OStar Red", "Wheat Heads" = "Wheat Head"
    low = {key(k): v for k, v in out.items()}
    miss = [n for n in names if key(n) not in low]
    json.dump({n: low[key(n)] for n in names if key(n) in low}, open(R / d.name / "desc.json", "w"), indent=1)
    print(f"{d.name:<28} classes {len(names):>2}, com descrição {len(names) - len(miss):>2}" + (f"  SEM: {miss} | seções: {list(out)[:8]}" if miss else ""))
