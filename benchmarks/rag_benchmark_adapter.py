"""Ablation adapters with the same corpus and model options across C–F."""

from ollama import Client

from .benchmark_cases import evidence_keys
from rag.answer import GenerationSettings, answer_question
from rag.documents import source_from_text
from rag.retrieval import HybridIndex, IndexSettings, OLLAMA_URL, SearchHit, build_chunks


def make_ask(args, corpus_sources):
    sources = [source_from_text(name, body, document_id=key) for key, name, body in corpus_sources()]
    client = Client(host=OLLAMA_URL, timeout=120)
    index_settings = IndexSettings(embedding_model=args.embedding)
    settings = GenerationSettings(
        model=args.model, top_k=4, hybrid=args.config in "DEF", verify=args.config == "F",
        reranker=args.model if args.config in "EF" else None,
    )
    index = HybridIndex(sources, index_settings, client) if args.config != "A" else None
    direct_parents, _ = build_chunks(sources, index_settings) if args.config == "A" else ({}, [])
    gold_documents = {key: source.document_id for source in sources for passage in source.passages
                      for key in evidence_keys(passage.text)}

    def ask(case):
        direct = None
        if args.config == "A":
            allowed = {gold_documents[key] for key in case.gold.split()}
            direct = [SearchHit(parent) for parent in direct_parents.values()
                      if not allowed or parent.document_id in allowed]
        turn = answer_question(case.question, settings, client, index=index, direct=direct)
        ranked = [evidence_keys(hit.chunk.text) for hit in turn.context.values()]
        cited = [evidence_keys(turn.context[p.source].chunk.text)
                 for claim in turn.claims for p in claim.evidence]
        return turn.text, ranked, cited, turn.status == "insufficient", {
            "input_tokens": turn.input_tokens,
            "output_tokens": turn.output_tokens,
            "truncated": turn.truncated,
            "verification": turn.checks,
        }

    return ask
