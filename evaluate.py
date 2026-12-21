"""Repeatable evaluation of default retrieval and excerpt modes (not LLM scores)."""
import csv
import json
from pathlib import Path
from rag_engine import ingest, KnowledgeIndex, answer_question, NO_EVIDENCE
ROOT = Path(__file__).resolve().parent

def evaluate():
    docs = [(p.name,p.read_bytes()) for p in sorted((ROOT/"sample_documents").glob("*.txt"))]
    chunks,_ = ingest(docs)
    index = KnowledgeIndex(chunks)
    cases = json.loads((ROOT/"tests"/"test_cases.json").read_text())
    rows = []
    for i,case in enumerate(cases,1):
        result = answer_question(index,case["question"],top_k=3)
        names = [s["filename"] for s in result["sources"]]
        expected = case["source"]
        matched = (expected in names) if expected else not names
        hit1 = (names[:1]==[expected]) if expected else not names
        phrase = (case["expected"].lower() in result["answer"].lower()) if expected else result["answer"]==NO_EVIDENCE
        rows.append(dict(id=i,question=case["question"],expected_source=expected or "NONE",
                         expected_phrase=case["expected"] or "ABSTAIN",top_sources="; ".join(names),
                         hit_at_1=hit1,hit_at_3=matched,expected_phrase_present=phrase,
                         answer=result["answer"].replace("\n"," ")))
    path = ROOT/"docs"/"evaluation_results.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    positives=rows[:12]; negatives=rows[12:]
    summary={"answerable":len(positives),"unanswerable":len(negatives),
             "retrieval_hit_at_1":int(sum(r["hit_at_1"] for r in positives)),
             "retrieval_hit_at_3":int(sum(r["hit_at_3"] for r in positives)),
             "expected_phrase_present":int(sum(r["expected_phrase_present"] for r in positives)),
             "unanswerable_abstained":int(sum(r["expected_phrase_present"] for r in negatives))}
    (ROOT/"docs"/"evaluation_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": evaluate()
