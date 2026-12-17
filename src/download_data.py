import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
BASE = "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/"
FILES = {
    "hetionet-v1.0-edges.sif.gz": "edges.sif.gz",
    "hetionet-v1.0-nodes.tsv": "nodes.tsv",
}

DATA.mkdir(exist_ok=True)
for remote, local in FILES.items():
    target = DATA / local
    if target.exists():
        print(f"skip {local}, already there")
        continue
    print(f"downloading {remote} -> {local}")
    urllib.request.urlretrieve(BASE + remote, target)
print("done")
