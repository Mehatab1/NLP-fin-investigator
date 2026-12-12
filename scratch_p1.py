from finvest.storage.database import Database
from finvest.investigation.facts import extract_facts
db = Database()
for c in db.all_chunks():
    if c['file_name'] == 'MSFT_2024-07-30_earnings_release.htm' and '36.8' in c['text']:
        for f in extract_facts(c):
            if abs(f['value'] - 36.8e9) < 1e8: print('SENT:', f['sentence'][:300], '| seg', f['segment'], f['fiscal_year'], f['quarter'])
from finvest.storage.knowledge_base import KnowledgeBase
from finvest.retrieval.retrievers import Retriever
from finvest.nlp.intent import load_intent_classifier
from finvest.investigation.investigator import Investigator
inv = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))
r = inv.investigate("Compare Apple's and Microsoft's operating margins for fiscal year 2024. Show revenue, operating income, calculated margin, and sources.")
print('RAW:', r['answer'])
for c in r['verification']['claims']: print(c['label'], c.get('numbers_grounded'), c.get('ungrounded_numbers'), c.get('derived_numbers'), '|', c['claim'][:200])
