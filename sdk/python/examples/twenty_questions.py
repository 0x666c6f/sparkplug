"""Asks twenty questions about one long document, which the server reads only once.

    python3 twenty_questions.py report.txt

Each request has the whole document in it. As it comes before the question, all prompts begin alike, and the
server takes what it has read already from its cache: `cached_tokens` says how much that was.
"""
import sys
from pathlib import Path

from sparkplug_client import Client

QUESTIONS = [
    "What is this about, in one sentence?",
    "Who wrote it?",
    "When was it written?",
    "For whom was it written?",
    "What is its main claim?",
    "What is the best argument for that?",
    "What is the weakest one?",
    "Which facts does it rely on?",
    "Which numbers matter most?",
    "Which people does it name?",
    "Which places does it name?",
    "Which terms does it define?",
    "What does it take for granted?",
    "What does it leave open?",
    "Does it contradict itself?",
    "Who would disagree with it?",
    "What has to happen next?",
    "What is the tone of it?",
    "Which sentence would you quote?",
    "What would be a good title?",
]

if len(sys.argv) != 2:
    sys.exit(__doc__)
client = Client()
document = Path(sys.argv[1]).read_text("utf-8")
prompt_tokens = cached_tokens = 0
for number, question in enumerate(QUESTIONS, 1):
    answer = client.chat(f"{document}\n\n{question}", max_completion_tokens=500)
    prompt_tokens += answer.usage.prompt_tokens
    cached_tokens += answer.usage.cached_tokens
    print(f"{number}. {question} ({answer.usage.cached_tokens} of {answer.usage.prompt_tokens} tokens cached)")
    print(answer.text + " […]" * (answer.finish_reason == "length"))
print(f"The prompts had {prompt_tokens} tokens, and the server read {prompt_tokens - cached_tokens} of them.")
