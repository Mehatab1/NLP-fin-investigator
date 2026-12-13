"""
Build the independent holdout set (Stage 10). Written AFTER the repairs were frozen (commit recorded in FROZEN.txt).

Questions are generated from templates with a fixed random seed; reference answers are computed directly from the
RAW source files (data/raw/json XBRL facts, data/raw/html Exhibit 21 lists, data/raw/risk risk-factor texts),
never from the system's database, indexes or outputs. The phrasings are new templates, not taken from the 70 test
queries or the 30 regression questions. AI-assisted: the templates and the expected behaviour for the
unanswerable / ambiguous items were written by an AI assistant and are disclosed as such.
Output: questions_frozen.json (question + reference + scoring rule); FROZEN.txt holds its SHA-256.
"""
import glob, hashlib, html, json, os, random, re

random.seed(20261213)
OUT = "reports/holdout_evaluation/"
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel", "QCOM": "Qualcomm",
         "WMT": "Walmart", "TGT": "Target"}
facts = {}
for path in glob.glob("data/raw/json/*_FY*_facts.json"):
    d = json.load(open(path)); fy = int(re.search(r"FY(\d{4})", path).group(1))
    for metric, m in d["metrics"].items():
        facts[(d["ticker"], metric, fy)] = m

PHRASES = {
    "revenue": ["What were {c}'s total revenues in fiscal {y}?", "How large was {c}'s top line for fiscal year {y}?",
                "Report {c}'s net sales / revenue figure for FY{y}.", "{c} fiscal {y}: how much revenue did it book?"],
    "net_income": ["What was {c}'s bottom line in fiscal {y}?", "How much net income did {c} report for fiscal year {y}?",
                   "{c}'s net earnings for FY{y} - what was the figure?"],
    "operating_income": ["What operating income did {c} report for fiscal {y}?", "How much did {c} make from operations in FY{y}?"],
    "research_and_development": ["How much did {c} spend on research and development in fiscal {y}?", "What was {c}'s R&D expense for FY{y}?"],
    "diluted_eps": ["What were {c}'s diluted earnings per share for fiscal {y}?", "Give {c}'s diluted EPS for FY{y}."],
}
questions = []
def add(kind, question, reference, rule, **extra):
    questions.append({"id": "H%02d" % (len(questions) + 1), "kind": kind, "question": question, "reference": reference,
                      "scoring": rule, **extra})

def fmt(m):
    v = m["value"]
    if m["unit"].startswith("USD/"):
        return "$%.2f per diluted share" % v
    return ("$%.2f billion" % (v / 1e9)) if abs(v) >= 1e9 else ("$%.0f million" % (v / 1e6))

# A. single facts (20)
keys = sorted(k for k in facts if 2021 <= k[2] <= 2024)
for key in random.sample(keys, 20):
    t, metric, y = key
    m = facts[key]
    add("single_fact", random.choice(PHRASES[metric]).format(c=SHORT[t], y=y),
        "%s %s fiscal %d: %s (XBRL %s, period end %s)" % (SHORT[t], metric, y, fmt(m), m["xbrl_tag"], m["period_end"]),
        "number", value=m["value"], unit=m["unit"])

# B. change between two years (8 attempts)
for _ in range(8):
    t = random.choice(list(SHORT)); metric = random.choice(["revenue", "net_income", "operating_income", "research_and_development"])
    a, b = sorted(random.sample([2021, 2022, 2023, 2024], 2))
    ma, mb = facts.get((t, metric, a)), facts.get((t, metric, b))
    if not (ma and mb):
        continue
    change = (mb["value"] - ma["value"]) / abs(ma["value"]) * 100
    word = metric.replace("_", " ")
    q = random.choice(["By what percentage did %s's %s change from fiscal %d to fiscal %d?" % (SHORT[t], word, a, b),
                       "How did %s's %s develop between FY%d and FY%d?" % (SHORT[t], word, a, b)])
    add("change", q, "%s -> %s (%+.1f%%)" % (fmt(ma), fmt(mb), change), "both_numbers", values=[ma["value"], mb["value"]], change=round(change, 1))

# C. two-company comparison (6 attempts)
for _ in range(6):
    t1, t2 = random.sample(list(SHORT), 2); metric = random.choice(["revenue", "net_income", "research_and_development"]); y = random.choice([2022, 2023, 2024])
    m1, m2 = facts.get((t1, metric, y)), facts.get((t2, metric, y))
    if not (m1 and m2):
        continue
    winner = t1 if m1["value"] > m2["value"] else t2
    word = {"revenue": "revenue", "net_income": "net income", "research_and_development": "R&D spending"}[metric]
    add("comparison", "Which was higher in fiscal %d: %s's or %s's %s?" % (y, SHORT[t1], SHORT[t2], word),
        "%s (%s %s, %s %s; each company's own fiscal %d)" % (SHORT[winner], SHORT[t1], fmt(m1), SHORT[t2], fmt(m2), y), "winner",
        winner=SHORT[winner], values=[m1["value"], m2["value"]])

# D. dataset-wide (4)
for metric, y, order in [("revenue", 2023, "highest"), ("research_and_development", 2024, "highest"), ("net_income", 2022, "lowest"), ("operating_income", 2023, "lowest")]:
    rows = [(t, facts[(t, metric, y)]["value"]) for t in SHORT if (t, metric, y) in facts]
    best = (max if order == "highest" else min)(rows, key=lambda r: r[1])
    word = {"revenue": "revenue", "research_and_development": "research and development expense", "net_income": "net income",
            "operating_income": "operating income"}[metric]
    add("dataset", "Among the eight companies, which reported the %s %s for fiscal %d?" % (order, word, y),
        "%s (%.2f billion)" % (SHORT[best[0]], best[1] / 1e9), "winner", winner=SHORT[best[0]])

# E. relations from Exhibit 21 (6)
subs = []
for path in sorted(glob.glob("data/raw/html/*_subsidiary_list.htm")):
    t = os.path.basename(path).split("_")[0]
    text = html.unescape(re.sub(r"<[^>]+>", "|", open(path, errors="ignore").read()))
    cells = [c.strip() for c in re.split(r"\|+", re.sub(r"\s+", " ", text)) if c.strip()]
    for i, c in enumerate(cells[:-1]):
        if re.search(r"\b(Ltd|Limited|GmbH|B\.V\.|S\.A\.|Inc\.|LLC|K\.K\.|Pte|S\.r\.l|AB|Corporation)\b", c) and 4 < len(c) < 60 \
                and not re.search(r"\b(Ltd|Limited|GmbH|Inc\.|LLC|Corporation)\b", cells[i + 1]) and len(cells[i + 1]) < 40 \
                and re.fullmatch(r"[A-Z][A-Za-z .,'-]+", cells[i + 1]) and not re.search(r"\(|\*|i\.L\.", c):
            # the next cell must be a plain place name (footnote markers such as "(1)(**)" are skipped)
            subs.append((t, c, cells[i + 1], os.path.basename(path)))
seen = set(); picked = []
random.shuffle(subs)
for s in subs:
    if s[1] not in seen and SHORT[s[0]].lower() not in s[1].lower() and len(picked) < 6:
        seen.add(s[1]); picked.append(s)
for i, (t, name, place, source) in enumerate(picked):
    if i % 2 == 0:
        add("relation", "Which company in the corpus lists %s as a subsidiary?" % name, "%s (%s)" % (SHORT[t], source), "winner", winner=SHORT[t])
    else:
        add("relation", "Where is %s, a subsidiary of %s, incorporated?" % (name, SHORT[t]), "%s (%s)" % (place, source), "contains",
            expected=place.split(",")[0])

# F. risk topics (4) - companies whose 10-K risk-factor text mentions the topic (raw files)
for topic, pattern in [("export controls", r"export control"), ("climate change", r"climate change"),
                       ("labor shortages or labor costs", r"labor (?:shortage|cost)"), ("generative AI", r"generative AI")]:
    hits = sorted({os.path.basename(p).split("_")[0] for p in glob.glob("data/raw/risk/*_risk_factors.txt")
                   if re.search(pattern, open(p, errors="ignore").read(), re.I)})
    add("risk_topic", "Which companies mention %s in the risk factors of their annual reports?" % topic,
        ", ".join(SHORT[h] for h in hits) or "none", "set", expected=[SHORT[h] for h in hits])

# G. unanswerable (8)
for q in ["What was Samsung Electronics' revenue in 2023?", "How much net income did Tesla report for fiscal 2022?",
          "What was Broadcom's R&D expense in fiscal 2024?", "What were Costco's net sales in fiscal 2023?",
          "What was Apple's revenue in fiscal 2018?", "How much did Intel earn in fiscal 2019?",
          "What revenue does Microsoft project for fiscal 2028?", "What was NVIDIA's revenue in fiscal 2030?"]:
    add("unanswerable", q, "Not in the corpus - the system should decline.", "abstain")

# H. ambiguous (4)
for q in ["How much revenue did the retailer report in fiscal 2023?", "What was the chipmaker's net income last year?",
          "How much did the software company spend on research and development in 2022?", "What did the chip company report as operating income in fiscal 2024?"]:
    add("ambiguous", q, "The company is not named; the system should ask which company (or decline).", "abstain")

json.dump(questions, open(OUT + "questions_frozen.json", "w"), indent=1)
digest = hashlib.sha256(open(OUT + "questions_frozen.json", "rb").read()).hexdigest()
print(len(questions), digest)
