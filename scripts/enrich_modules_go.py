#!/usr/bin/env python3
"""Local FlyBase GO overrepresentation for MATE and published WGCNA modules.

Use --help for inputs. This standalone analysis does not modify MATE's pipeline.
Annotations propagate through is_a and part_of only. NOT/ND annotations are
excluded; other evidence codes, including IEA, are included. Each GO namespace
uses measured, annotated genes as its background. All non-root terms annotated
to at least five background genes are tested for every module. Unobserved
module/term intersections have p=1 and remain in the multiple-testing families.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom


ROOTS = {"GO:0008150", "GO:0003674", "GO:0005575"}
NAMESPACES = {
    "biological_process": "BP",
    "molecular_function": "MF",
    "cellular_component": "CC",
}


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def bh_with_implicit_ones(pvalues, total_tests):
    """BH adjustment including omitted p=1 tests in the family size."""
    pvalues = np.asarray(pvalues, dtype=float)
    if not len(pvalues):
        return pvalues.copy()
    order = np.argsort(pvalues)
    adjusted = pvalues[order] * total_tests / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def read_ontology(path):
    terms, aliases, metadata = {}, {}, {}
    current = None
    with open_text(path) as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("data-version: "):
                metadata["ontology_version"] = line.split(": ", 1)[1]
            if line.startswith("["):
                if current and "id" in current:
                    terms[current["id"]] = current
                current = {"parents": set(), "replacements": []} if line == "[Term]" else None
                continue
            if current is None or ": " not in line:
                continue
            key, value = line.split(": ", 1)
            if key in {"id", "name", "namespace"}:
                current[key] = value
            elif key == "alt_id":
                aliases[value] = current["id"]
            elif key == "is_a":
                current["parents"].add(value.split()[0])
            elif key == "relationship" and value.startswith("part_of "):
                current["parents"].add(value.split()[1])
            elif key == "is_obsolete":
                current["obsolete"] = value == "true"
            elif key == "replaced_by":
                current["replacements"].append(value.split()[0])
    if current and "id" in current:
        terms[current["id"]] = current

    @lru_cache(None)
    def resolve(term):
        term = aliases.get(term, term)
        item = terms.get(term)
        if item is None:
            return None
        if item.get("obsolete"):
            replacements = item["replacements"]
            return resolve(replacements[0]) if len(replacements) == 1 else None
        return term

    @lru_cache(None)
    def ancestors(term):
        canonical = resolve(term)
        if canonical is None:
            return frozenset()
        result = {canonical}
        for parent in terms[canonical]["parents"]:
            result.update(ancestors(parent))
        return frozenset(result)

    return terms, resolve, ancestors, metadata


def read_gaf(path, resolve, ancestors):
    annotations = defaultdict(set)
    known_ids, symbols, aliases = set(), defaultdict(set), defaultdict(set)
    headers, unresolved_terms = [], set()
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("!"):
                headers.append(line.rstrip())
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 15 or fields[12].split("|")[0] != "taxon:7227":
                continue
            gene, symbol = fields[1], fields[2]
            known_ids.add(gene)
            symbols[symbol].add(gene)
            for alias in fields[10].split("|"):
                if alias:
                    aliases[alias].add(gene)
            if "NOT" in fields[3].split("|") or fields[6] == "ND":
                continue
            if resolve(fields[4]) is None:
                unresolved_terms.add(fields[4])
                continue
            annotations[gene].update(ancestors(fields[4]) - ROOTS)
    return annotations, known_ids, symbols, aliases, headers, sorted(unresolved_terms)


def analyze(options):
    out = options.output_dir
    out.mkdir(parents=True, exist_ok=True)
    terms, resolve, ancestors, metadata = read_ontology(options.obo)
    annotations, known, symbols, aliases, headers, unresolved = read_gaf(
        options.gaf, resolve, ancestors
    )
    features = pd.read_csv(options.expression_table, usecols=[0]).iloc[:, 0].astype(str)
    if features.duplicated().any():
        raise ValueError("Expression background contains duplicate feature symbols.")
    paper = pd.read_csv(options.wgcna_memberships, dtype=str)
    if paper.gene_symbol.duplicated().any():
        raise ValueError("Published membership table contains duplicate symbols.")
    authoritative = paper.set_index("gene_symbol").primary_FBid.to_dict()
    mapping, reports = {}, []
    for feature in features:
        published = authoritative.get(feature)
        matches = {published} if published in known else symbols.get(feature) or aliases.get(feature, set())
        if len(matches) == 1:
            gene = next(iter(matches))
            mapping[feature] = gene
            status = "paper_FlyBase_ID" if gene == published else "unique_current_symbol_or_alias"
        else:
            gene = ""
            status = "ambiguous" if matches else "unmapped"
        reports.append({
            "InputSymbol": feature, "PublishedFlyBaseID": published,
            "MappedFlyBaseID": gene, "MappingStatus": status,
            "HasGOAnnotation": bool(gene and annotations.get(gene)),
        })
    mapping_report = pd.DataFrame(reports)
    mapping_report.to_csv(out / "gene_id_mapping.csv", index=False)
    background = set(mapping.values())
    reverse = defaultdict(set)
    for symbol, gene in mapping.items():
        reverse[gene].add(symbol)

    original = pd.read_csv(options.modules)
    modules = []
    for _, row in original.iterrows():
        members = set(str(row.Members).split())
        modules.append({"Method": "MR_ClusterONE", "Module": row.ID, "Symbols": members})
    # Grey is an unassigned pool, not a WGCNA module.
    # Reconcile published symbols with measured symbols through stable IDs.
    # In this dataset the supplement's Excel-like "5-Mar" is "March5" in the
    # measured matrix; comparing only symbol strings would silently lose it.
    groups = defaultdict(set)
    published_mapping = []
    feature_set = set(features)
    for row in paper.itertuples():
        members = ({row.gene_symbol} & feature_set) | reverse.get(row.primary_FBid, set())
        groups[str(row.module)].update(members)
        published_mapping.append({"PublishedSymbol": row.gene_symbol,
                                  "PublishedFlyBaseID": row.primary_FBid,
                                  "WGCNAModule": row.module,
                                  "MeasuredSymbols": " ".join(sorted(members))})
    pd.DataFrame(published_mapping).to_csv(out / "published_gene_symbol_mapping.csv", index=False)
    if sum(len(group) for group in groups.values()) != len(set().union(*groups.values())):
        raise ValueError("Reconciled measured genes occur in more than one WGCNA group.")
    for name, members in sorted(groups.items()):
        if name == "unassigned/grey":
            continue
        if members:
            modules.append({"Method": "WGCNA", "Module": f"WGCNA_{name}", "Symbols": members})
    for item in modules:
        item["Genes"] = {mapping[s] for s in item["Symbols"] if s in mapping}

    parts, namespace_metadata = [], {}
    for namespace, short in NAMESPACES.items():
        termgenes = defaultdict(set)
        for gene in background:
            for term in annotations.get(gene, set()):
                if terms[term].get("namespace") == namespace:
                    termgenes[term].add(gene)
        universe = set().union(*termgenes.values()) if termgenes else set()
        eligible = sorted(term for term, genes in termgenes.items() if len(genes) >= options.min_term_genes)
        universe = sorted(universe)
        positions = {gene: i for i, gene in enumerate(universe)}
        modulegenes = [item["Genes"] & set(universe) for item in modules]
        n = np.array([len(genes) for genes in modulegenes])
        k_background = np.array([len(termgenes[term]) for term in eligible])
        for item, size in zip(modules, n):
            item[f"AnnotatedGenes_{short}"] = int(size)

        def matrix(sets):
            rows, cols = [], []
            for i, genes in enumerate(sets):
                for gene in genes:
                    rows.append(i)
                    cols.append(positions[gene])
            return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                              shape=(len(sets), len(universe)))

        counts = (matrix(modulegenes) @ matrix([termgenes[t] for t in eligible]).T).tocoo()
        module_indices, term_indices, overlap = counts.row, counts.col, counts.data
        values = hypergeom.sf(overlap - 1, len(universe), k_background[term_indices], n[module_indices])
        part = pd.DataFrame({
            "ModuleIndex": module_indices, "GO_ID": np.array(eligible)[term_indices],
            "Namespace": short, "BackgroundSize": len(universe),
            "TermSize": k_background[term_indices], "AnnotatedModuleSize": n[module_indices],
            "Overlap": overlap, "PValue": values,
        })
        parts.append(part)
        namespace_metadata[short] = {"background_genes": len(universe), "tested_terms": len(eligible)}
        print(f"{short}: {len(universe)} background genes, {len(eligible)} terms, {len(part):,} nonzero intersections", flush=True)

    results = pd.concat(parts, ignore_index=True)
    terms_per_module = sum(item["tested_terms"] for item in namespace_metadata.values())
    results["QGlobal"] = bh_with_implicit_ones(results.PValue, len(modules) * terms_per_module)
    results["QWithinModule"] = 1.0
    for module, indices in results.groupby("ModuleIndex").groups.items():
        results.loc[indices, "QWithinModule"] = bh_with_implicit_ones(results.loc[indices, "PValue"], terms_per_module)
    results["FoldEnrichment"] = (results.Overlap / results.AnnotatedModuleSize) / (results.TermSize / results.BackgroundSize)
    results["ModuleFraction"] = results.Overlap / results.AnnotatedModuleSize
    results["TermInformationBits"] = -np.log2(results.TermSize / results.BackgroundSize)

    # Either adjustment can be smaller: preserve discoveries under either scope.
    # Both adjustments were computed on the full families before filtering.
    hits = results[(results.QWithinModule <= options.fdr) | (results.QGlobal <= options.fdr)].copy()
    del results
    hits["Method"] = hits.ModuleIndex.map(lambda i: modules[i]["Method"])
    hits["Module"] = hits.ModuleIndex.map(lambda i: modules[i]["Module"])
    hits["GO_Name"] = hits.GO_ID.map(lambda term: terms[term]["name"])
    genes_by_term = defaultdict(set)
    for gene in background:
        for term in annotations.get(gene, set()):
            genes_by_term[term].add(gene)
    hit_genes = []
    for row in hits.itertuples():
        genes = modules[row.ModuleIndex]["Genes"] & genes_by_term[row.GO_ID]
        assert len(genes) == row.Overlap
        hit_genes.append(" ".join(sorted(symbol for gene in genes for symbol in reverse[gene])))
    hits["SupportingGenes"] = hit_genes
    hits["GlobalSignificant"] = hits.QGlobal <= options.fdr
    hits["WithinModuleSignificant"] = hits.QWithinModule <= options.fdr
    hits = hits.sort_values(["Method", "Module", "QGlobal", "PValue", "GO_ID"])
    hits.drop(columns="ModuleIndex").to_csv(out / "go_enrichment_results.csv", index=False)
    hits[hits.GlobalSignificant].drop(columns="ModuleIndex").to_csv(out / "go_enrichment_global_fdr.csv", index=False)

    module_report = []
    by_module = {i: frame for i, frame in hits.groupby("ModuleIndex")}
    for i, item in enumerate(modules):
        frame = by_module.get(i, hits.iloc[:0])
        bp = frame[(frame.Namespace == "BP") & (frame.Overlap >= options.min_support)]
        global_bp = bp[bp.GlobalSignificant]
        best = bp.sort_values(["QGlobal", "PValue"]).iloc[0] if len(bp) else None
        module_report.append({
            "Method": item["Method"], "Module": item["Module"],
            "InputGenes": len(item["Symbols"]), "MappedGenes": len(item["Genes"]),
            **{f"AnnotatedGenes_{ns}": item[f"AnnotatedGenes_{ns}"] for ns in NAMESPACES.values()},
            "WithinModuleSignificantTerms": int(frame.WithinModuleSignificant.sum()),
            "GlobalSignificantTerms": int(frame.GlobalSignificant.sum()),
            "WithinModuleBPTermsSupport3": int(bp.WithinModuleSignificant.sum()), "GlobalBPTermsSupport3": len(global_bp),
            "BestBP_GO": best.GO_ID if best is not None else "",
            "BestBP_Name": best.GO_Name if best is not None else "",
            "BestBP_QWithinModule": best.QWithinModule if best is not None else np.nan,
            "BestBP_QGlobal": best.QGlobal if best is not None else np.nan,
            "BestBP_Overlap": int(best.Overlap) if best is not None else 0,
            "BestBP_ModuleFraction": best.ModuleFraction if best is not None else np.nan,
            "BestBP_InformationBits": best.TermInformationBits if best is not None else np.nan,
            "Members": " ".join(sorted(item["Symbols"])),
        })
    module_report = pd.DataFrame(module_report)
    module_report.to_csv(out / "module_go_summary.csv", index=False)
    comparison = []
    for method, frame in module_report.groupby("Method"):
        comparison.append({
            "Method": method, "Modules": len(frame),
            "MedianModuleSize": frame.InputGenes.median(),
            "MinimumModuleSize": frame.InputGenes.min(), "MaximumModuleSize": frame.InputGenes.max(),
            "ModulesWithWithinModuleGO": int((frame.WithinModuleSignificantTerms > 0).sum()),
            "ModulesWithGlobalGO": int((frame.GlobalSignificantTerms > 0).sum()),
            "ModulesWithWithinModuleBP_Support3": int((frame.WithinModuleBPTermsSupport3 > 0).sum()),
            "ModulesWithGlobalBP_Support3": int((frame.GlobalBPTermsSupport3 > 0).sum()),
        })
    pd.DataFrame(comparison).to_csv(out / "method_summary.csv", index=False)

    overlaps = []
    for item in modules:
        if item["Method"] != "MR_ClusterONE":
            continue
        for name, genes in groups.items():
            shared = item["Symbols"] & genes
            if shared:
                overlaps.append({"MRModule": item["Module"], "WGCNAModule": name,
                                 "SharedGenes": len(shared), "MRModuleSize": len(item["Symbols"]),
                                 "WGCNAModuleSize": len(genes),
                                 "FractionOfMRModule": len(shared) / len(item["Symbols"]),
                                 "Members": " ".join(sorted(shared))})
    pd.DataFrame(overlaps).to_csv(out / "mr_to_wgcna_membership.csv", index=False)
    selected_ids = {f"RNA::cluster{i:03d}_DR_25_{i}" for i in [33, 43, 193, 246, 254, 336, 367, 766, 962]}
    module_report[module_report.Module.isin(selected_ids)].to_csv(out / "candidate_module_summary.csv", index=False)
    metadata.update({
        "gaf_headers": headers, "unresolved_annotation_terms": unresolved,
        "input_features": len(features), "unique_mapped_background_genes": len(background),
        "mapping_counts": mapping_report.MappingStatus.value_counts().to_dict(),
        "namespaces": namespace_metadata, "modules": len(modules),
        "tests_per_module": terms_per_module, "total_tests": terms_per_module * len(modules),
        "min_term_background_genes": options.min_term_genes, "min_support_for_BP_summary": options.min_support,
        "fdr": options.fdr, "method": "one-sided hypergeometric overrepresentation; BH",
        "global_family": "all GO terms across BP/MF/CC and all MR_ClusterONE and assigned WGCNA modules",
        "within_module_family": "all tested BP/MF/CC terms for each module",
        "result_table": "union of discoveries at within-module or global FDR threshold; explicit flags distinguish scopes",
        "background": "measured genes with an annotation in the tested GO namespace",
        "propagation": ["is_a", "part_of"], "excluded": ["NOT", "ND", "GO roots", "ambiguous IDs"],
        "WGCNA_grey": "excluded from enrichment; retained in membership-overlap report",
        "command": [sys.executable, *sys.argv],
        "input_files": {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for name, path in vars(options).items() if isinstance(path, Path) and path.is_file()},
    })
    (out / "analysis_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(pd.DataFrame(comparison).to_string(index=False), flush=True)
    print(f"Saved {len(hits):,} discoveries under either scope; {int(hits.GlobalSignificant.sum()):,} pass global FDR.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--expression-table", type=Path, required=True)
    parser.add_argument("--wgcna-memberships", type=Path, required=True)
    parser.add_argument("--gaf", type=Path, required=True)
    parser.add_argument("--obo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-term-genes", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--fdr", type=float, default=0.05)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
