import sys
from src import pipeline
agent = pipeline.build() if "--build" in sys.argv else pipeline.load()
qs = [a for a in sys.argv[1:] if a != "--build"] or [
    "Can I take ibuprofen with warfarin?", "Is MRI covered under Plan Gold?", "chest pain, what do I do?"]
for q in qs:
    r = agent.answer(q)
    print(f"\nQ: {q}\nescalated={r['escalated']} sources={r['sources']}\n{r['answer']}\n" + "-" * 60)
