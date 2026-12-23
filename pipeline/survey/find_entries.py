"""List every cryo-EM PDB entry that contains a full-length RyR2 chain, with title, resolution, organism and ligands."""
import os
import json, urllib.request
from pathlib import Path
HERE = Path(os.environ.get("RYR_SURVEY") or Path(__file__).resolve().parent).resolve()

def post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "User-Agent": "ryr2-site-survey"})
    return json.loads(urllib.request.urlopen(request, timeout=120).read())

def term(attribute, operator, value):
    return {"type": "terminal", "service": "text", "parameters": {"attribute": attribute, "operator": operator, "value": value}}

names = {"type": "group", "logical_operator": "or", "nodes": [
    term("rcsb_entity_source_organism.rcsb_gene_name.value", "exact_match", "RYR2"),
    term("rcsb_entity_source_organism.rcsb_gene_name.value", "exact_match", "Ryr2"),
    term("rcsb_polymer_entity.pdbx_description", "contains_phrase", "ryanodine receptor 2"),
    term("rcsb_polymer_entity.pdbx_description", "contains_words", "RyR2")]}
query = {"query": {"type": "group", "logical_operator": "and", "nodes": [names, term("exptl.method", "exact_match", "ELECTRON MICROSCOPY")]},
         "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 1000}}}
found = post("https://search.rcsb.org/rcsbsearch/v2/query", query)
ids = sorted(hit["identifier"] for hit in found["result_set"])
print("search hits", len(ids))
graphql = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title} rcsb_entry_info{resolution_combined} rcsb_accession_info{initial_release_date}
 rcsb_primary_citation{title journal_abbrev year} nonpolymer_entities{nonpolymer_comp{chem_comp{id}}}
 polymer_entities{rcsb_polymer_entity{pdbx_description} entity_poly{rcsb_sample_sequence_length} rcsb_entity_source_organism{scientific_name}}}}"""
rows = []
for start in range(0, len(ids), 80):
    data = post("https://data.rcsb.org/graphql", {"query": graphql, "variables": {"ids": ids[start:start + 80]}})
    for e in data["data"]["entries"]:
        longest = max(e["polymer_entities"], key=lambda p: p["entity_poly"]["rcsb_sample_sequence_length"] or 0)
        length = longest["entity_poly"]["rcsb_sample_sequence_length"] or 0
        organism = (longest.get("rcsb_entity_source_organism") or [{}])[0].get("scientific_name")
        citation = e.get("rcsb_primary_citation") or {}
        rows.append({"id": e["rcsb_id"], "title": e["struct"]["title"], "resolution": (e["rcsb_entry_info"]["resolution_combined"] or [None])[0],
                     "released": (e["rcsb_accession_info"]["initial_release_date"] or "")[:10], "organism": organism, "length": length,
                     "description": longest["rcsb_polymer_entity"]["pdbx_description"],
                     "ligands": sorted({n["nonpolymer_comp"]["chem_comp"]["id"] for n in (e.get("nonpolymer_entities") or [])}),
                     "citation": f"{citation.get('journal_abbrev')} {citation.get('year')}: {citation.get('title')}"})
full = [r for r in rows if r["length"] >= 4000]
(HERE / "entries.json").write_text(json.dumps(full, indent=1), encoding="utf-8", newline="\n")
print("full-length entries", len(full), "| dropped short", len(rows) - len(full))
from collections import Counter
print(Counter(r["organism"] for r in full))
print(Counter(r["citation"][:90] for r in full).most_common(30))
