#!/usr/bin/env python3
"""Local chemical-class and KEGG pathway ORA for measured metabolite modules.

Mapping and chemical categories are explicit CSV inputs for review. Primary
pathway tests exclude ambiguous identities and proposed mapping corrections.
Sensitivity cases use documented corrections and shared/possible pathway
membership of mixed peaks. Each assay feature is counted once per set.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def bh(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return values
    order = np.argsort(values)
    adjusted = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def pathway_library(ref):
    available = {}
    for line in (ref / "kegg_dme_pathways.tsv").read_text().splitlines():
        identifier, name = line.split("\t", 1)
        available[identifier[-5:]] = name
    permitted = {}
    section = subsection = ""
    for line in (ref / "kegg_pathway_hierarchy.txt").read_text().splitlines():
        if line.startswith("A"):
            section = line[1:].strip()
        elif line.startswith("B"):
            subsection = line[1:].strip()
        elif line.startswith("C") and section == "Metabolism" and subsection != "Global and overview maps":
            match = re.match(r"C\s+(\d{5})\s+(.+)", line)
            if match and match[1] in available:
                permitted[match[1]] = {"name": match[2], "category": subsection}
    compounds = defaultdict(set)
    for line in (ref / "kegg_compound_pathways.tsv").read_text().splitlines():
        pathway, compound = line.split("\t")
        code = pathway[-5:]
        if code in permitted:
            compounds[code].add(compound.split(":")[-1])
    return permitted, compounds


def ora(modules, universe, sets, names, library, scenario):
    rows = []
    for module, members in modules.items():
        query = members & universe
        for term, features in sets.items():
            reference = features & universe
            support = query & reference
            N, n, K, k = len(universe), len(query), len(reference), len(support)
            pvalue = float(hypergeom.sf(k - 1, N, K, n)) if N and n and K and k else 1.0
            rows.append({
                "Library": library, "MappingScenario": scenario, "Module": module,
                "SetID": term, "SetName": names[term], "BackgroundN": N,
                "ModuleN": n, "SetBackgroundK": K, "OverlapK": k,
                "ModuleFraction": k / n if n else np.nan,
                "FoldEnrichment": (k / n) / (K / N) if n and K else np.nan,
                "PValue": pvalue, "SupportingFeatures": " ".join(sorted(support)),
                "MinimumSupport3": k >= 3,
            })
    result = pd.DataFrame(rows)
    result["QAcrossModulesAndSets"] = bh(result.PValue)
    result["SignificantFDR05"] = result.QAcrossModulesAndSets <= .05
    return result


def analyze(options):
    out = options.output_dir
    out.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(options.mapping, keep_default_na=False)
    definitions = pd.read_csv(options.classes, keep_default_na=False)
    source = pd.read_csv(options.modules)
    measured = set(audit.Feature)
    if len(measured) != len(audit):
        raise ValueError("Duplicate measured-feature names in mapping audit.")
    if set(definitions.Feature) != measured or definitions.Feature.duplicated().any():
        raise ValueError("Broad classes must form a complete, nonduplicated measured-feature partition.")
    modules = {row.ID: set(row.Members.split()) for row in source.itertuples()}
    if any(not members <= measured for members in modules.values()):
        raise ValueError("Module contains features outside the measured background.")
    classes = {name: set(frame.Feature) for name, frame in definitions.groupby("Class")}
    composition = []
    for module, members in modules.items():
        for name, features in classes.items():
            shared = members & features
            composition.append({"Module": module, "Class": name,
                                "ClassCount": len(shared), "ModuleSize": len(members),
                                "ModuleFraction": len(shared) / len(members),
                                "BackgroundClassCount": len(features), "BackgroundN": len(measured),
                                "Members": " ".join(sorted(shared))})
    pd.DataFrame(composition).to_csv(out / "chemical_class_composition.csv", index=False)
    eligible_classes = {name: features for name, features in classes.items() if len(features) >= 3}
    class_results = ora(modules, measured, eligible_classes,
                        {name: name for name in eligible_classes}, "Curated chemical categories", "all_measured_features")
    class_results.sort_values(["QAcrossModulesAndSets", "PValue"]).to_csv(out / "chemical_class_enrichment.csv", index=False)

    names, compounds = pathway_library(options.references)
    scenarios = {
        "strict_primary": {}, "curated_single_ids": {},
        "mixed_shared_membership": {}, "mixed_possible_membership": {},
    }
    for row in audit.itertuples():
        if row.PrimaryKEGG:
            scenarios["strict_primary"][row.Feature] = {row.PrimaryKEGG}
        if row.CuratedSensitivityKEGG:
            scenarios["curated_single_ids"][row.Feature] = {row.CuratedSensitivityKEGG}
        candidates = ({row.CuratedSensitivityKEGG} if row.CuratedSensitivityKEGG
                      else set(filter(None, row.AlternativeKEGGs.split(";"))))
        if candidates:
            scenarios["mixed_shared_membership"][row.Feature] = candidates
            scenarios["mixed_possible_membership"][row.Feature] = candidates

    # Fixed pathway testing family for comparable sensitivity scenarios. Select
    # pathways using possible measured coverage only, never module membership.
    possible = scenarios["mixed_possible_membership"]
    eligible_paths = {term for term, cpds in compounds.items()
                      if sum(bool(ids & cpds) for ids in possible.values()) >= 3}
    pathway_frames, memberships, coverage = [], [], []
    for scenario, mapping in scenarios.items():
        shared_policy = scenario == "mixed_shared_membership"
        all_sets = {}
        for term, cpds in compounds.items():
            all_sets[term] = {feature for feature, ids in mapping.items()
                              if (ids <= cpds if shared_policy else bool(ids & cpds))}
        universe = set().union(*all_sets.values())
        sets = {term: all_sets.get(term, set()) for term in sorted(eligible_paths)}
        frame = ora(modules, universe, sets, {term: names[term]["name"] for term in sets},
                    "KEGG metabolism; Drosophila-listed reference maps", scenario)
        frame["SetCategory"] = frame.SetID.map(lambda term: names[term]["category"])
        pathway_frames.append(frame)
        for module, members in modules.items():
            coverage.append({"MappingScenario": scenario, "Module": module,
                             "MeasuredBackgroundN": len(measured), "IDMappedBackgroundN": len(mapping),
                             "PathwayAnnotatedBackgroundN": len(universe),
                             "TotalModuleFeatures": len(members),
                             "IDMappedModuleFeatures": len(members & set(mapping)),
                             "PathwayAnnotatedModuleFeatures": len(members & universe)})
        for term, members in sets.items():
            memberships.append({"MappingScenario": scenario, "Pathway": f"dme{term}",
                                "Name": names[term]["name"], "Category": names[term]["category"],
                                "MeasuredFeatureCount": len(members),
                                "MeasuredFeatures": " ".join(sorted(members))})
    pathway_results = pd.concat(pathway_frames, ignore_index=True)
    pathway_results.sort_values(["MappingScenario", "QAcrossModulesAndSets", "PValue"]).to_csv(out / "pathway_enrichment_all_scenarios.csv", index=False)
    pathway_results[pathway_results.MappingScenario == "strict_primary"].sort_values(
        ["QAcrossModulesAndSets", "PValue"]).to_csv(out / "pathway_enrichment_primary.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "mapping_coverage_by_module.csv", index=False)
    pd.DataFrame(memberships).to_csv(out / "measured_pathway_membership.csv", index=False)

    # Show all tests, not only discoveries, and compare primary hits directly
    # with each sensitivity scenario. These are alternative assumptions, not
    # probabilistic confidence bounds on compound identity.
    comparisons = pathway_results.pivot(index=["Module", "SetID", "SetName"],
                                       columns="MappingScenario", values="QAcrossModulesAndSets")
    comparisons.columns = [f"Q_{name}" for name in comparisons.columns]
    comparisons.reset_index().to_csv(out / "pathway_mapping_sensitivity.csv", index=False)
    reports = []
    for module, members in modules.items():
        cr = class_results[class_results.Module == module].sort_values("QAcrossModulesAndSets")
        pr = pathway_results[(pathway_results.Module == module) &
                             (pathway_results.MappingScenario == "strict_primary")].sort_values("QAcrossModulesAndSets")
        supported = pr[pr.SignificantFDR05 & pr.MinimumSupport3]
        significant_class = cr[cr.SignificantFDR05 & cr.MinimumSupport3]
        reports.append({"Module": module, "MeasuredFeatures": len(members),
                        "SignificantChemicalCategoriesSupport3": len(significant_class),
                        "TopChemicalCategory": significant_class.iloc[0].SetName if len(significant_class) else "",
                        "TopChemicalCategoryQ": significant_class.iloc[0].QAcrossModulesAndSets if len(significant_class) else np.nan,
                        "SignificantPrimaryPathwaysSupport3": len(supported),
                        "TopPrimaryPathway": supported.iloc[0].SetName if len(supported) else "",
                        "TopPrimaryPathwayQ": supported.iloc[0].QAcrossModulesAndSets if len(supported) else np.nan,
                        "MinimumPrimaryPathwayQ": pr.iloc[0].QAcrossModulesAndSets,
                        "Members": " ".join(sorted(members))})
    pd.DataFrame(reports).to_csv(out / "module_metabolite_enrichment_summary.csv", index=False)
    manifest = {
        "command": [sys.executable, *sys.argv], "measured_background": len(measured),
        "primary_mapped_features": len(scenarios["strict_primary"]),
        "tested_chemical_categories": len(eligible_classes), "tested_pathways": len(eligible_paths),
        "method": "one-sided hypergeometric overrepresentation; BH FDR",
        "chemical_FDR_family": "all module/category pairs, including zero-overlap p=1 tests",
        "pathway_FDR_family": "all module/pathway pairs per mapping scenario, including zero-overlap p=1 tests",
        "primary_pathway_background": "measured features with an accepted single ID and membership in at least one Drosophila-listed non-overview metabolic reference map",
        "pathway_scope": "Drosophila-listed metabolic maps, using KEGG reference compound membership; not a reaction-by-reaction Drosophila reconstruction",
        "chemical_categories": "analyst-curated descriptive partition, reviewed independently of module temporal patterns; not a formal chemical ontology",
        "sensitivity": "documented corrections and common/possible pathway membership of mixed measurements; each peak counts once per pathway",
        "minimum_reporting_support": 3, "FDR_threshold": .05,
        "not_tested": ["pathway activity", "metabolic flux", "causal regulation", "temporal delay significance"],
        "source_urls": {
            "paper_compound_annotations": "https://www.nature.com/articles/s42255-025-01351-5 (Supplementary Table 6)",
            "KEGG_compounds": "https://rest.kegg.jp/list/compound",
            "Drosophila_pathways": "https://rest.kegg.jp/list/pathway/dme",
            "reference_pathway_compounds": "https://rest.kegg.jp/link/compound/pathway",
            "KEGG_pathway_hierarchy": "https://rest.kegg.jp/get/br:br08901",
            "KEGG_chemical_categories": "https://rest.kegg.jp/get/br:br08001",
            "L_lactate_CAS_check": "https://pubchem.ncbi.nlm.nih.gov/compound/23664767",
        },
        "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [options.modules, options.mapping, options.classes, *options.references.iterdir()]
                   if path.is_file()},
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(pd.DataFrame(reports).to_string(index=False), flush=True)
    print('Pathway sensitivity discoveries (FDR <= .05, >=3 supporting features):', flush=True)
    print(pathway_results[pathway_results.SignificantFDR05 & pathway_results.MinimumSupport3].groupby('MappingScenario').size().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
