import re, glob, html, json, sys
import pandas as pd
man = pd.read_csv("data/manifest.csv"); man["base"] = man.file.str.split("/").str[-1]; man = man.set_index("base")
def acc(f):
    try: url = man.loc[f, "source_url"]
    except KeyError: return ""
    m = re.search(r"/data/\d+/(\d{10})(\d{2})(\d{6})/", str(url)); return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""
def text(p):
    t = open(p, errors="ignore").read()
    if p.endswith((".htm", ".html")): t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t)
def find(globpat, pattern, width=260, maxn=3):
    out = []
    for p in sorted(glob.glob(globpat)):
        t = text(p)
        for m in list(re.finditer(pattern, t, re.I))[:maxn]:
            out.append((p.split("/")[-1], acc(p.split("/")[-1]), t[max(0, m.start()-width): m.end()+width]))
    return out
Q = {
 "UQ04": ("data/raw/html/QCOM_2024-11-06*", r"business outlook|guidance|First Quarter Fiscal 2025|Q1 FY25|FY25"),
 "UQ05": ("data/raw/html/TGT_*earn*", r"shrink|theft|organized retail crime"),
 "UQ07": ("data/raw/html/AMD_2024*earn*", r"MI300"),
 "UQ08": ("data/raw/html/INTC_2023-01-26*", r"14\.0 billion"),
 "UQ11": ("data/raw/html/QCOM_2023-02-02*", r"Revenues?\s*\$?\s*9[.,]4|first quarter|First Quarter Results"),
 "UQ16": ("data/raw/risk/AAPL_2024*risk_factors.txt", r"COVID"),
 "UQ18": ("data/raw/*/WMT_*earn*", r"Walmart U\.S\.[^.]{0,80}(President|CEO|chief executive)|John Furner"),
 "UQ19": ("data/raw/*/MSFT_*earn*", r"Nuance|ZeniMax|acqui(red|sition) of"),
 "UQ20": ("data/raw/html/NVDA_2024*subsid*", r"Mellanox"),
 "UQ21": ("data/raw/*/AMD_2022*earn*", r"Xilinx"),
 "UQ22": ("data/raw/html/WMT_2024-0[25]*", r"stock split|split"),
 "UQ23": ("data/raw/html/INTC_2022-07*", r"net (loss|income)|GAAP"),
 "UQ24a": ("data/raw/*/INTC_2021-0[14]*", r"Gelsinger"),
 "UQ24b": ("data/raw/*/QCOM_2021*", r"Amon"),
 "UQ27": ("data/raw/html/TGT_2024-03-05*", r"53 weeks|53-week"),
 "UQ30": ("data/raw/*/QCOM_*", r"\bArm\b|Arriver|Veoneer"),
}
want = sys.argv[1:] or list(Q)
for k in want:
    g, p = Q[k]
    res = find(g, p)
    print("#####", k, len(res))
    for f, a, snip in res[:4]: print(" ", f, a, "|", snip[:520])
print("INTC 2022-07 files:", glob.glob("data/raw/*/INTC_2022-07*"))
print("Santa Clara datelines:", sorted({p.split('/')[-1].split('_')[0] for p in glob.glob('data/raw/*/*earn*') if 'SANTA CLARA' in text(p).upper()}))
