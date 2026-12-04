# Pick COCO 5k-test images whose captions name exactly one animal from data/facts/animal_young.txt,
# plus a random sample of all images (for CLIP's image mean), and extract them.
import csv, glob, json, os, random, re, sys, zipfile
root, out = sys.argv[1], sys.argv[2]
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--nlphuji--mscoco_2014_5k_test_image_text_retrieval/snapshots/*/"))[0]
animals = [l.split("|")[0].strip() for l in open(os.path.join(root, "data/facts/animal_young.txt")) if "|" in l and not l.startswith("#")]
animals = [a for a in animals if a not in ("human", "fish")]
plural = {"sheep": "sheep", "deer": "deer", "goose": "geese", "fox": "foxes", "wolf": "wolves", "butterfly": "butterflies", "turkey": "turkeys", "platypus": "platypuses"}
forms = {a: {a, plural.get(a, a + "s")} for a in animals}
csv.field_size_limit(10**9)
rows = list(csv.DictReader(open(os.path.join(snap, "test_5k_mscoco_2014.csv"))))
labelled, everything = [], []
for r in rows:
    caps = json.loads(r["tokens"])
    count = {a: sum(any(t in forms[a] for t in c) for c in caps) for a in animals}
    strong = [a for a, n in count.items() if n >= 3]
    weak = [a for a, n in count.items() if n >= 1]
    everything.append(r["filename"])
    if len(strong) == 1 and len(weak) == 1:
        labelled.append({"file": r["filename"], "animal": strong[0], "caption": " ".join(caps[0])})
random.seed(7)
by = {}
for x in labelled:
    by.setdefault(x["animal"], []).append(x)
keep = [x for a in sorted(by) for x in by[a][:25]]
sample = random.sample(everything, 400)
os.makedirs(os.path.join(out, "images"), exist_ok=True)
z = zipfile.ZipFile(glob.glob(os.path.join(snap, "images_mscoco_2014_5k_test.zip"))[0])
need = {x["file"] for x in keep} | set(sample)
for f in need:
    with open(os.path.join(out, "images", f), "wb") as w:
        w.write(z.read("images_mscoco_2014_5k_test/" + f))
json.dump({"labelled": keep, "sample": sample}, open(os.path.join(out, "coco.json"), "w"), indent=1)
print({a: len(v) for a, v in sorted(by.items())}, "kept", len(keep), "sample", len(sample), "files", len(need))
