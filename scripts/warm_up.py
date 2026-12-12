"""Load all models once (and download them if needed) so the first question in a demo is fast."""

import time

from finvest.investigation.investigator import Investigator
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval.retrievers import Retriever
from finvest.storage.knowledge_base import KnowledgeBase

started = time.perf_counter()
investigator = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))
investigator.investigate("What was Apple's revenue in fiscal 2023?")
print(f"Models loaded and warmed up in {time.perf_counter() - started:.0f} s")
