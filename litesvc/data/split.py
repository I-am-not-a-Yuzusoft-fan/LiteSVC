import csv
from collections import Counter

with (
    open("notes/lan.csv") as source,
    open("notes/lan_split.csv", "w", newline="") as out,
):
    w = csv.writer(out)
    w.writerow(["file", "split", "flags"])
    counts = Counter()
    for r in csv.DictReader(source):
        flags = [
            k
            for k, v in dict(
                short=float(r["seconds"]) < 1,
                long=float(r["seconds"]) > 10,
                quiet=float(r["active25"]) < 0.5,
                weak_pitch=float(r["periodic"]) < 0.2,
                peak=int(r["nearclip"]) > 50,
            ).items()
            if v
        ]
        n = int(r["file"].split("_")[1].split(".")[0])
        group = (
            "review"
            if flags
            else ("train" if n % 200 < 160 else "val" if n % 200 < 180 else "test")
        )
        counts[group] += 1
        counts[group + " minutes"] += float(r["active25"]) / 60
        w.writerow([r["file"], group, "|".join(flags)])
    print(counts)
