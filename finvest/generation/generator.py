"""
Answer generation with a small local instruction-tuned LLM (no API calls).

Default model: Qwen2.5-7B-Instruct (Apache-2.0), chosen in experiment G1 over the
0.5B and 1.5B versions (see config.GENERATOR_MODEL). The model only phrases the answer; the facts,
contradictions and inferences are computed by the system before generation,
and every generated sentence is checked afterwards by the verifier.

Prompt design
  - numbered evidence passages [1]..[n] with source file and date
  - the structured facts and computed inferences
  - strict rules: use only the evidence, cite [n] after every sentence,
    say explicitly when the evidence is insufficient
Greedy decoding (no sampling) keeps answers reproducible.
"""

import time
from functools import lru_cache

import torch

from finvest import config

SYSTEM_PROMPT = (
    "You are a careful financial investigation assistant. Answer the question using ONLY the numbered "
    "evidence passages. After every sentence put the number of the passage that supports it, like [2]. "
    "The extracted facts list is taken from the same passages and can be used directly. "
    "Official SEC figures take precedence over analyst notes; if they disagree, state the official figure "
    "and describe the difference as a conflict. A negative net income is a net loss. "
    "Do not use outside knowledge. Keep numbers exactly as written in the evidence. Only if neither the facts "
    "nor the passages contain the answer, write: 'The evidence does not contain enough information about <topic>.' "
    "Answer in at most 5 short sentences."
)


@lru_cache(maxsize=2)
def load_generator(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="cuda" if torch.cuda.is_available() else None)
    model.eval()
    return tokenizer, model


def build_prompt(question, evidence, facts_text="", max_words_per_passage=170):
    passages = []
    for number, item in enumerate(evidence, start=1):
        words = item["text"].split()
        text = " ".join(words[:max_words_per_passage])
        passages.append(f"[{number}] ({item['file_name']}, {item.get('document_date') or 'no date'}) {text}")
    user = f"Question: {question}\n\n"
    if facts_text:
        user += f"Facts extracted and computed by the system (each refers to a passage):\n{facts_text}\n\n"
    user += "Evidence passages:\n" + "\n\n".join(passages) + "\n\nAnswer:"
    return user


@torch.no_grad()
def generate(question, evidence, facts_text="", model_name=config.GENERATOR_MODEL,
             max_new_tokens=config.MAX_NEW_TOKENS):
    """Return (answer text, statistics dict)."""
    tokenizer, model = load_generator(model_name)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, evidence, facts_text)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    started = time.perf_counter()
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    seconds = time.perf_counter() - started
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, {"prompt_tokens": int(inputs["input_ids"].shape[1]), "new_tokens": int(len(new_tokens)),
                    "generation_seconds": round(seconds, 2), "model": model_name}
