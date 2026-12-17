"""
Create the training / validation data for the query-intent classifier.

Queries are generated from templates. Each intent has many templates written
in different styles (questions, commands, keyword-style). The split is made BY
TEMPLATE: validation templates are never seen in training, so the validation
score measures generalisation to new phrasings, not memorised templates.
The hand-written evaluation queries (evaluation/queries.json) are written
separately and are NOT generated from these templates. Because the random template
filling can still produce an evaluation question word for word (it produced test
queries R01, R11 and U02 before 16 Dec 2026), every generated query that matches an
evaluation question (case, spacing and final punctuation ignored) is dropped; the
dropped queries are listed when the script runs.

Intents
  exact         exact terms, figures or document names
  semantic      meaning-based questions without exact terms
  temporal      questions about a period or a change over time
  relationship  who/what is connected to whom (executives, subsidiaries, acquisitions)
  multi_hop     needs several retrievals: comparisons, contradictions, combinations

Run:  python -m scripts.make_intent_data
"""

import json
import random

from finvest import config

COMPANIES = ["Apple", "Microsoft", "NVIDIA", "AMD", "Intel", "Qualcomm", "Walmart", "Target",
             "Oracle", "IBM", "Cisco", "Nike", "Costco", "Adobe", "Netflix", "Tesla"]
METRICS = ["revenue", "net income", "operating income", "diluted EPS", "gross margin",
           "R&D expense", "operating cash flow", "free cash flow", "data center revenue", "dividend"]
YEARS = ["2021", "2022", "2023", "2024", "fiscal 2022", "fiscal 2023", "fiscal 2024", "FY2023", "FY24"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4", "the first quarter", "the second quarter", "the third quarter", "the fourth quarter"]
TERMS = ["Item 2.02", "Exhibit 99.1", "Exhibit 21", "non-GAAP", "GAAP diluted EPS", "Form 8-K",
         "share repurchase", "forward-looking statements", "segment information", "Annual Report on Form 10-K"]
TOPICS = ["artificial intelligence demand", "supply chain problems", "inventory levels", "consumer spending",
          "pricing pressure", "cloud growth", "PC market weakness", "gaming demand", "store traffic", "chip shortages"]

TEMPLATES = {
    "exact": [
        "What does {company}'s press release say under \"{term}\"?",
        "Find the exact {metric} figure in {company}'s {term} filing",
        "{company} {term}",
        "Show the paragraph mentioning \"{term}\" for {company}",
        "Which {company} document contains the phrase \"{term}\"?",
        "Quote the {term} section of {company}",
        "{company} reported {metric} exact number",
        "Where is \"{term}\" defined by {company}?",
        "List documents with the term {term}",
        "exact wording of {company} {term} disclosure",
        "Search for \"{metric}\" in {company}'s Form 8-K",
        "Give me the line containing {term} from {company}",
    ],
    "semantic": [
        "How does {company} describe its business outlook?",
        "What did {company} say about {topic}?",
        "Why did {company}'s management sound cautious?",
        "Explain how {topic} is affecting {company}",
        "What risks does {company} see for its business?",
        "Summarise {company}'s comments on {topic}",
        "Is {company} optimistic about future demand?",
        "What are the main growth drivers for {company}?",
        "How is {company} positioning itself in the market?",
        "Which companies talk about {topic}?",
        "What does management highlight as strengths?",
        "Describe the overall tone of {company}'s results announcement",
    ],
    "temporal": [
        "What was {company}'s {metric} in {year}?",
        "How did {company}'s {metric} change from {year} to {year2}?",
        "{company} {metric} {quarter} {year}",
        "What was the {metric} of {company} for {quarter} of {year}?",
        "Show the trend of {company}'s {metric} over the last three years",
        "Did {company}'s {metric} increase or decrease in {year}?",
        "When did {company} report its highest {metric}?",
        "{company}'s {metric} growth year over year in {year}",
        "How much did {company} earn in {quarter} {year}?",
        "What happened to {company}'s {metric} after {year}?",
        "Latest quarterly {metric} for {company}",
        "{metric} of {company} between {year} and {year2}",
    ],
    "relationship": [
        "Who is the CEO of {company}?",
        "Who is {company}'s chief financial officer?",
        "Which subsidiaries does {company} own?",
        "Where are {company}'s subsidiaries incorporated?",
        "Which company did {company} acquire?",
        "Who leads {company}?",
        "Is {company} the parent company of any Irish entity?",
        "List executives quoted in {company}'s releases",
        "What companies has {company} bought?",
        "Who founded {company} and what is their role?",
        "Name the subsidiaries of {company} in the Netherlands",
        "Which person is the CFO at {company}?",
    ],
    "multi_hop": [
        "Compare {company} and {company2} {metric} in {year}",
        "Which had higher {metric} in {year}, {company} or {company2}?",
        "Do the analyst notes about {company} contradict the official filings?",
        "Is the {metric} reported for {company} consistent across all documents?",
        "Did the CEO of {company} comment on {topic}, and how did {metric} develop that year?",
        "How did {company}'s {metric} change from {year} to {year2} and what explanation did management give?",
        "Rank {company}, {company2} and {company3} by {metric} in {year}",
        "Are there conflicting figures for {company}'s {metric}?",
        "Which of {company} and {company2} grew {metric} faster between {year} and {year2}?",
        "Combine {company}'s {metric} and its subsidiaries list: where does it operate and how big is it?",
        "Was {company}'s {metric} in {year} higher than {company2}'s and by how much?",
        "Check whether the reported {metric} of {company} contradicts {company2}'s claims",
    ],
}


def fill(template, generator):
    companies = generator.sample(COMPANIES, 3)
    years = sorted(generator.sample(["2021", "2022", "2023", "2024"], 2))
    return template.format(
        company=companies[0], company2=companies[1], company3=companies[2],
        metric=generator.choice(METRICS), year=generator.choice(YEARS) if "{year2}" not in template else years[0],
        year2=years[1], quarter=generator.choice(QUARTERS), term=generator.choice(TERMS),
        topic=generator.choice(TOPICS),
    )


EVALUATION_FILES = ["evaluation/queries.json", "evaluation/dev_queries.json", "evaluation/paraphrase_queries.json",
                    "evaluation/paraphrase_queries_heldout.json", "evaluation/stress_test_questions.json",
                    "reports/unseen_question_evaluation/questions_frozen.json",
                    "reports/holdout_evaluation/questions_frozen.json", "reports/fresh_holdout/questions_frozen.json"]


def normalise(text):
    return " ".join(text.lower().split()).rstrip("?.! ")


def evaluation_questions():
    """Every question of every evaluation set present in the project (normalised)."""
    found = set()
    for name in EVALUATION_FILES:
        path = config.PROJECT_ROOT / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.values() if isinstance(data, dict) else [item.get("question", "") for item in data]
        found.update(normalise(text) for text in items if isinstance(text, str))
    return found


def main(samples_per_template=25, seed=13):
    generator = random.Random(seed)
    train, validation = [], []
    excluded, dropped = evaluation_questions(), []
    for intent, templates in TEMPLATES.items():
        # Template-level split: the last 3 templates of every intent are validation-only
        for number, template in enumerate(templates):
            target = validation if number >= len(templates) - 3 else train
            seen = set()
            for _ in range(samples_per_template):
                query = fill(template, generator)
                if normalise(query) in excluded:     # never train on an evaluation question
                    dropped.append(query)
                    continue
                if query not in seen:
                    seen.add(query)
                    target.append({"query": query, "intent": intent})
    generator.shuffle(train)
    output_dir = config.DATA_DIR / "intent"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.json").write_text(json.dumps(train, indent=1), encoding="utf-8")
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=1), encoding="utf-8")
    print(f"train: {len(train)}  validation: {len(validation)}")
    print(f"dropped {len(dropped)} generated queries that match evaluation questions: {sorted(set(dropped))}")


if __name__ == "__main__":
    main()
