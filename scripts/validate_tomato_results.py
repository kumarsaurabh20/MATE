#!/usr/bin/env python3
"""Audit the supplied tomato MATE run and evaluate predefined pathway references.

Reads existing results/databases without modifying them. The original run used
pooled mock controls; Mk1 is the matched fungal mock (user confirmation,
2026-11-25). Newly calculated comparisons are explicitly labeled by control.
Run from the repository root; defaults reproduce the accompanying validation.
"""
import argparse
import contextlib
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import unquote

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mate-validation-mpl")
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mate import __version__
from mate.fingerprints import calculate_sigma
from mate.lag import _lag_similarity, _continuous_shift_similarity
from mate.trajectories import calculate_trajectory_descriptors

TIMES = np.array([12., 24., 48.])
TCOLS = ['T1_12', 'T2_24', 'T3_48']
CONDITIONS = ['Cf', 'Ct', 'Mz']
FAL = [f'Solyc12g100{x}' for x in [240, 250, 260, 270]]
PAL = ['Solyc10g086180', 'Solyc03g117870']
THT = [f'Solyc08g068{x}' for x in [790, 730, 770, 780, 690, 710]]
EXTRA_THT = ['Solyc08g068700', 'Solyc08g068720', 'Solyc08g006730']
PAL_MET = ['M243T650', 'M284T651', 'M446T648', 'M468T649', 'M469T650', 'M470T650']
HCAA = ['M316T672', 'M300T887', 'M330T918', 'M344T1055', 'M284T1010',
        'M285T1011', 'M162T1011', 'M170T887']
METS = ['M225T2033'] + PAL_MET + ['M316T772'] + HCAA
GENES = FAL + PAL + THT + EXTRA_THT
COLORS = {'Falcarindiol': '#2878b5', 'PAL': '#d58b25', 'THT/HCAA': '#8b4ba5'}
REFERENCES = [dict(Pathway='Falcarindiol' if f in FAL+['M225T2033'] else
                   'PAL' if f in PAL+PAL_MET else 'THT/HCAA', Feature=f,
                   Modality='RNA' if f.startswith('Solyc') else 'MET',
                   ReferenceType=('Experimentally supported pathway gene' if f in FAL else
                       'Author-annotated falcarindiol ion' if f == 'M225T2033' else
                       'Published computational association' if f in PAL+PAL_MET+[THT[0], 'M316T772'] else
                       'Literature gene panel / provisional metabolite candidate'))
              for f in GENES + METS]


def base(identifier):
    return re.sub(r'\.\d+(?:\.\d+)?$', '', str(identifier))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def normalize(x, center=True):
    a = np.asarray(x, float).copy()
    if center: a -= a.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, norm, out=np.zeros_like(a), where=norm > 0)


def cosine(a, b, center=True):
    return float(np.dot(normalize(a, center), normalize(b, center)))


def matrix_similarity(a, b, center=True):
    return normalize(a, center) @ normalize(b, center).T


def ordinal_ranks(values, labels):
    """Signed descending ordinal ranks, exact ties by lexical partner ID."""
    out = np.empty_like(values, dtype=float)
    lexical = np.argsort(np.asarray(labels, str), kind='stable')
    for i, row in enumerate(values):
        order = lexical[np.argsort(-row[lexical], kind='stable')]
        out[i, order] = np.arange(1, len(order)+1)
    return out


def mutual_rank_matrix(corr, rlabels, mlabels, cutoff=.2):
    masked = np.where(np.abs(corr) >= cutoff, corr, -np.inf)
    ranks_r = ordinal_ranks(masked, mlabels)
    ranks_m = ordinal_ranks(masked.T, rlabels).T
    return np.where(np.isfinite(masked), np.sqrt(ranks_r * ranks_m), np.nan)


def discrete_scores(a, b):
    """Reproduce MATE: full-trajectory centering before index alignment."""
    an, bn = normalize(a), normalize(b)
    scores, errors = [], []
    for k in [-1, 0, 1]:
        ar, br = (an[:, 1:], bn[:, :-1]) if k < 0 else (an[:, :-1], bn[:, 1:]) if k > 0 else (an, bn)
        scores.append(matrix_similarity(ar, br, center=False))
        errors.append(np.sqrt(np.maximum(0, ((ar**2).sum(1)[:, None] +
            (br**2).sum(1)[None, :] - 2 * ar @ br.T) / ar.shape[1])))
    stack, err = np.stack(scores), np.stack(errors)
    best = np.argmax(stack, axis=0)
    # Match MATE's smaller-RMSE tie break, preserving [-1,0,1] order otherwise.
    for k in range(3):
        tied = (stack[k] == np.take_along_axis(stack, best[None], axis=0)[0]) & \
               (err[k] < np.take_along_axis(err, best[None], axis=0)[0])
        best[tied] = k
    return stack[1], np.take_along_axis(stack, best[None], axis=0)[0], best - 1


def continuous_scores(a, b):
    grid = np.arange(12, 49, 3, dtype=float)
    r = np.array([np.interp(grid, TIMES, row) for row in a])
    m = np.array([np.interp(grid, TIMES, row) for row in b])
    lags = np.arange(-12, 13, 3)
    scores = []
    for lag in lags:
        if lag > 0: ar, br = r[:, :-lag//3], m[:, lag//3:]
        elif lag < 0: ar, br = r[:, -lag//3:], m[:, :lag//3]
        else: ar, br = r, m
        scores.append(matrix_similarity(ar, br))
    stack = np.stack(scores)
    # Exact ties have smaller RMSE for larger aligned grids, otherwise original order.
    err = np.sqrt(np.maximum(0, 2 * (1-stack)) /
                  np.array([13-abs(k)//3 for k in lags])[:, None, None])
    best = np.argmax(stack, axis=0)
    for k in range(len(lags)):
        tied = (stack[k] == np.take_along_axis(stack, best[None], axis=0)[0]) & \
               (err[k] < np.take_along_axis(err, best[None], axis=0)[0])
        best[tied] = k
    return stack[4], np.take_along_axis(stack, best[None], axis=0)[0], lags[best]


def responses(matrix, metadata, control='Mk1', metric='effect_size'):
    selected = metadata.copy()
    reference = selected.condition.eq('MK')
    if control != 'pooled': reference &= selected['sample'].str.startswith(control+'_')
    blocks = []
    for condition in CONDITIONS:
        series = []
        for t in TIMES.astype(int):
            a = matrix.loc[:, selected.loc[reference & selected.time.eq(t), 'sample']].values
            b = matrix.loc[:, selected.loc[selected.condition.eq(condition) & selected.time.eq(t), 'sample']].values
            delta = b.mean(1) - a.mean(1)
            if metric == 'effect_size':
                pooled = ((a.shape[1]-1)*a.var(1, ddof=1) + (b.shape[1]-1)*b.var(1, ddof=1)) / (a.shape[1]+b.shape[1]-2)
                delta = np.divide(delta, np.sqrt(pooled), out=delta.copy(), where=pooled > 0)
            series.append(delta)
        blocks.append(np.column_stack(series))
    return np.stack(blocks)  # condition x feature x time


def parse_annotation(path):
    rows = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            c = line.rstrip().split('\t')
            if len(c) != 9 or c[2] != 'gene': continue
            attrs = dict(piece.split('=', 1) for piece in c[8].split(';') if '=' in piece)
            identifier = attrs.get('gene_id', attrs.get('ID', '').replace('gene:', ''))
            rows.append(dict(Gene=base(identifier), AnnotationID=identifier, Chromosome=c[0],
                             Start=int(c[3]), End=int(c[4]), Strand=c[6],
                             Description=unquote(attrs.get('description', '')),
                             Annotation='Ensembl Plants 40; SL2.50; ITAG2.4'))
    return pd.DataFrame(rows).drop_duplicates('Gene')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data_tomato')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data_tomato/validation_2026-11-25')
    parser.add_argument('--permutations', type=int, default=2000)
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--seed', type=int, default=20261125)
    args = parser.parse_args()
    data, out = args.data_dir.resolve(), args.output_dir.resolve()
    for directory in ['tables', 'figures', 'sources']: (out/directory).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tables = {}
    def save(name, frame):
        tables[name] = frame
        frame.to_csv(out/'tables'/f'{name}.csv', index=False)
        print(f'{name}: {len(frame)} rows', flush=True)

    metadata = pd.read_csv(data/'new_fungal_pheno.txt')
    assert metadata['sample'].is_unique
    input_paths = {'RNA': data/'jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv',
                   'MET': data/'jeon2020_fungal_metabolomics_feature_zscaled.csv'}
    matrix = {k: pd.read_csv(v, index_col=0) for k, v in input_paths.items()}
    raw_rna = pd.read_csv(data/'extra_files/rnaseq.rpkm.csv', index_col=0).rename(columns=lambda c: c.replace('Mk_', 'Mk1_'))
    raw_met = pd.read_csv(data/'extra_files/jeon2020_filtered_metabolomics.csv', index_col=0)
    full_rna = pd.read_csv(data/'extra_files/jeon2020_fungal_transcriptomics_feature_zscaled.csv', index_col=0)
    mapping = pd.read_csv(data/'extra_files/jeon2020_fungal_sample_mapping.csv')
    raw_met_selected = raw_met.loc[:, mapping.SourceSample].copy()
    raw_met_selected.columns = mapping.Sample
    modules = {k: pd.read_csv(data/f'results/MATE_{k}_modules.csv') for k in matrix}
    fingerprints = {k: pd.read_csv(data/f'results/MATE_{k}_global_fingerprints.csv').set_index('ID') for k in matrix}
    observed = {k: pd.read_csv(data/f'results/MATE_{k}_trajectory_descriptors.csv') for k in matrix}
    exact = {k: {base(i): str(i) for i in m.index} for k, m in matrix.items()}
    full_exact = {base(i): str(i) for i in full_rna.index}
    memberships, sets = {}, {}
    for modality, frame in modules.items():
        for row in frame.itertuples():
            values = row.Members.split()
            assert len(values) == len(set(values)) and not any(v.startswith(('gene:', 'metabolite:')) for v in values)
            sets[row.ID] = set(values)
            for f in values: memberships.setdefault((modality, base(f)), []).append(row.ID)
    save('01_reference_panel', pd.DataFrame(REFERENCES))
    audit, prov, network, database_modules = [], {}, {}, {}
    database_paths = {'RNA':data/'tomato_coex.sqlite', 'MET':data/'tomato_coabun.sqlite'}
    for modality, path in database_paths.items():
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as conn:
            prefix = 'tomato_fungal'
            p = json.loads(conn.execute(f'SELECT provenance_json FROM {prefix}_MR_provenance').fetchone()[0])
            prov[modality] = p
            assert p['network_type'] == 'unimodal' and p['ranking']['version'] == 'distinct-partners-v1'
            source_hash = sha(input_paths[modality])
            assert source_hash in p['input_sha256'].values(), 'Input differs from network generation input'
            dbmods = pd.read_sql_query(f'SELECT * FROM {prefix}_clone_DR_25', conn)
            database_modules[modality] = dbmods
            assert {frozenset(s.split()) for s in dbmods.Members} == {frozenset(s.split()) for s in modules[modality].Members}
            nodes = pd.read_sql_query(f'SELECT * FROM {prefix}_nodes', conn)
            reference_ids = [exact[modality][r['Feature']] for r in REFERENCES
                             if r['Modality'] == modality and r['Feature'] in exact[modality]]
            qs = ','.join('?' for _ in reference_ids)
            edges = pd.read_sql_query(f'SELECT * FROM {prefix}_MR_edges WHERE metabolite IN ({qs}) OR gene IN ({qs})', conn,
                                      params=reference_ids+reference_ids)
            weights = pd.read_sql_query(f'SELECT * FROM {prefix}_MR_weights_DR_25 WHERE metabolite IN ({qs}) OR gene IN ({qs})',conn,
                                        params=reference_ids+reference_ids)
            network[modality] = (nodes, edges, weights)
        x = matrix[modality].loc[:, metadata['sample']]
        raw = (raw_rna if modality == 'RNA' else raw_met_selected).loc[x.index, x.columns]
        z = (raw.values - raw.values.mean(1, keepdims=True)) / raw.values.std(1, keepdims=True)
        errors = []
        for identifier in fingerprints[modality].index:
            block = x.loc[list(sets[identifier]), x.columns]
            # SVD sign is deterministic relative to the module mean.
            expected = calculate_sigma(block)
            errors.append(np.max(np.abs(expected - fingerprints[modality].loc[identifier, x.columns].to_numpy(float))))
        audit.append(dict(Modality=modality, InputFeatures=len(x), NetworkNodes=len(nodes),
                          Modules=len(modules[modality]), Samples=len(x.columns),
                          MaxAbsRowMean=np.abs(x.mean(1)).max(), MinRowPopulationSD=x.std(1, ddof=0).min(),
                          MaxRowPopulationSD=x.std(1, ddof=0).max(),
                          MaxResidualToRawFeatureZ=np.nanmax(np.abs(z-x.values)),
                          MaxFingerprintReconstructionError=max(errors), InputHashMatchesNetwork=True,
                          ModuleSetsMatchDatabase=True, NetworkType=p['network_type'],
                          RankingConvention=p['ranking']['version'], InputSHA256=source_hash,
                          Normalization='feature-wise z-score of RPKM; no log transform' if modality=='RNA' else
                          'feature-wise z-score of supplied LC-MS intensity matrix',
                          MissingSamples=';'.join(sorted(set(metadata['sample'])-set(x.columns)))))
        print('Verified',modality,'fingerprints/network provenance',flush=True)
    save('02_input_and_provenance_audit',pd.DataFrame(audit))
    save('03_sample_design',metadata.assign(ReferenceUse=metadata['sample'].apply(
        lambda s: 'Matched fungal reference' if s.startswith('Mk1_') else 'Other mock panel; pooled in saved run' if s.startswith('Mk2_') else 'Treatment'),
        MetabolomicsSource=metadata['sample'].map(mapping.set_index('Sample').SourceSample)))
    (out/'sources/upstream_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')

    recovery, membership_rows = [], []
    embedded = pd.read_csv(data/'results/MATE_joint_umap_embedding.csv')
    discrete = pd.read_csv(data/'results/MATE_cross_omics_lag_all_pairs.csv')
    continuous = pd.read_csv(data/'results/MATE_continuous_lag_all_pairs.csv')
    assert len(discrete) == 3*len(modules['RNA'])*len(modules['MET'])
    for ref in REFERENCES:
        mod, f = ref['Modality'], ref['Feature']
        identifier = exact[mod].get(f, '')
        node_df, edge_df, weight_df = network[mod]
        found_modules = memberships.get((mod,f), [])
        in_original = f in ({base(i) for i in raw_rna.index} if mod=='RNA' else set(raw_met.index))
        in_prefilter = f in full_exact if mod == 'RNA' else f in matrix['MET'].index
        in_network = identifier in set(node_df.label)
        degree = int(((edge_df.metabolite==identifier)|(edge_df.gene==identifier)).sum()) if identifier else 0
        weighted_degree = int(((weight_df.metabolite==identifier)|(weight_df.gene==identifier)).sum()) if identifier else 0
        in_lag = discrete.TranscriptModule.isin(found_modules).any() if mod=='RNA' else discrete.MetaboliteModule.isin(found_modules).any()
        recovery.append({**ref,'ExactInputID':identifier or full_exact.get(f,''), 'PresentInOriginal':in_original,
                         'PresentBeforeFiltering':in_prefilter,'PresentInFilteredInput':bool(identifier),
                         'PresentInNetwork':in_network,'NetworkDegree':degree,'DR25WeightedDegree':weighted_degree,
                         'ModuleMembership':';'.join(found_modules),'PresentInMATE':bool(found_modules),
                         'PresentInEmbedding':embedded.Members.str.split().apply(lambda v: any(base(i)==f for i in v)).any(),
                         'PresentInLagAnalysis':bool(in_lag),
                         'EvidenceCategory':'Evaluable' if found_modules else 'Not evaluable with available MATE input',
                         'ReasonForExclusion': '' if found_modules else 'Excluded by supplied gene-list filter' if in_prefilter and not identifier else
                         'Absent from available source matrix' if not in_original else 'Not assigned to a module'})
        for module in found_modules:
            membership_rows.append({**ref,'ExactInputID':identifier,'Module':module,'ModuleSize':len(sets[module]),'DecayRate':25})
    save('04_reference_recovery',pd.DataFrame(recovery))
    save('05_reference_module_membership',pd.DataFrame(membership_rows))
    relevant = {k: sorted({m for (layer,f),mm in memberships.items() if layer==k and f in GENES+METS for m in mm}) for k in matrix}

    # Recalculate treatment responses from the same fingerprints; change only controls.
    module_response = {}
    feature_response = {}
    description_frames = []
    for control in ['pooled','Mk1','Mk2']:
        md = metadata[~metadata['sample'].str.startswith(('Mk2_' if control=='Mk1' else 'Mk1_' if control=='Mk2' else '__none__'))].copy()
        for mod in matrix:
            fp = fingerprints[mod].reset_index()
            with contextlib.redirect_stdout(io.StringIO()):
                desc = calculate_trajectory_descriptors(fp,md,reference_condition='MK',trajectory_metric='effect_size',effect_size_threshold=.5)
            if control=='pooled':
                saved = observed[mod].set_index('StateID').sort_index()
                calculated = desc.set_index('StateID').sort_index()
                assert np.allclose(saved[TCOLS],calculated[TCOLS],atol=1e-9)
                assert (saved.Pattern == calculated.Pattern).all(), 'Nondefault transition threshold: investigate'
            desc['ControlStrategy'] = control
            desc['AUC_Hours'] = np.trapezoid(desc[TCOLS].values,x=TIMES,axis=1)
            desc['AUC_Note'] = 'Saved MATE AUC uses unit-spaced steps; AUC_Hours uses 12/24/48 h'
            description_frames.append(desc[desc.ID.isin(relevant[mod])].assign(Modality=mod))
            for condition in CONDITIONS:
                rows = desc[desc.Condition.eq(condition)].set_index('ID').loc[fingerprints[mod].index]
                module_response[(control,mod,condition)] = rows[TCOLS].values
            for metric in ['effect_size','delta']:
                feature_response[(control,mod,metric)] = responses(matrix[mod],metadata,control,metric)
    save('06_reference_module_trajectories',pd.concat(description_frames,ignore_index=True))
    save('07_transition_threshold_audit',pd.DataFrame([dict(Threshold=.5,Metric='effect_size',
        SavedPatternsReproduced=True,Source='mate.trajectories.transition_label_metric',
        Interpretation='UP/DOWN classify changes in standardized response, not absolute abundance',
        MatchedReference='Mk1 confirmed by user 2026-11-25',SourceMock2hLabel='12-hour typo confirmed by user 2026-11-25')]))

    feature_metrics = []
    for mod in matrix:
        positions={str(v):i for i,v in enumerate(matrix[mod].index)}
        for f in GENES if mod=='RNA' else METS:
            identifier=exact[mod].get(f)
            if not identifier:continue
            i=positions[identifier]
            for control in ['pooled','Mk1','Mk2']:
                for ci, condition in enumerate(CONDITIONS):
                    d=feature_response[(control,mod,'effect_size')][ci,i]
                    delta=feature_response[(control,mod,'delta')][ci,i]
                    vals=matrix[mod].loc[identifier]
                    for ti,t in enumerate(TIMES.astype(int)):
                        samples=metadata.loc[metadata.condition.eq(condition)&metadata.time.eq(t),'sample']
                        y=vals[samples].values
                        feature_metrics.append(dict(Feature=f,ExactInputID=identifier,Modality=mod,Condition=condition,
                            ControlStrategy=control,Time=t,MeanFeatureZ=y.mean(),SDFeatureZ=y.std(ddof=1),NReplicates=len(y),
                            ResponseDeltaZ=delta[ti],ResponseEffectSize=d[ti],
                            PeakPositiveDeltaTime=TIMES[np.argmax(delta)],PeakAbsoluteDeltaTime=TIMES[np.argmax(np.abs(delta))],
                            PeakEffectSizeTime=TIMES[np.argmax(d)],EffectSizePattern='-'.join('UP' if x>.5 else 'DOWN' if x<-.5 else 'FLAT' for x in np.diff(d)),
                            AUC_DeltaHours=np.trapezoid(delta,x=TIMES),AUC_EffectSizeHours=np.trapezoid(d,x=TIMES)))
    save('08_reference_feature_trajectories',pd.DataFrame(feature_metrics))

    # Cohesion and overlap are assessed on actual member sets, counting overlaps once.
    composition, overlaps, represent = [], [], []
    for mod in matrix:
        fp=fingerprints[mod]
        for identifier in relevant[mod]:
            member_ids=sorted(sets[identifier])
            values=matrix[mod].loc[member_ids,metadata['sample']].values
            corr=matrix_similarity(values,values)
            tri=corr[np.triu_indices(len(values),1)]
            dbrow=database_modules[mod].iloc[int(re.search(r'cluster(\d+)',identifier).group(1))-1]
            refs=[f for f in GENES+METS if any(base(s)==f for s in member_ids)]
            paths=sorted({r['Pathway'] for r in REFERENCES if r['Feature'] in refs})
            composition.append(dict(Modality=mod,Module=identifier,Size=len(member_ids),ReferenceFeatures=';'.join(refs),
                ReferencePathways=';'.join(paths),ReferenceCount=len(refs),
                FalcarindiolGeneCount=len(set(refs)&set(FAL)),FalcarindiolGeneRecovery=len(set(refs)&set(FAL))/4,
                MedianInternalPearson=float(np.median(tri)) if len(tri) else np.nan,
                MinimumInternalPearson=float(np.min(tri)) if len(tri) else np.nan,
                NegativePairFraction=float(np.mean(tri<0)) if len(tri) else np.nan,
                ClusterONEQuality=float(str(dbrow.get('Quality','nan')).replace(',','.')),
                ClusterONEPValue=float(str(dbrow.get('P-value','nan')).replace(',','.')),
                FunctionalEnrichment='Not available; no tomato GO enrichment supplied'))
            for f in refs:
                i=matrix[mod].index.get_loc(exact[mod][f])
                for ci,condition in enumerate(CONDITIONS):
                    for control in ['pooled','Mk1','Mk2']:
                        feat=feature_response[(control,mod,'effect_size')][ci,i]
                        module=module_response[(control,mod,condition)][fp.index.get_loc(identifier)]
                        represent.append(dict(Feature=f,Module=identifier,Condition=condition,ControlStrategy=control,
                            PearsonShape=cosine(feat,module),PeakFeatureTime=TIMES[np.argmax(feat)],PeakModuleTime=TIMES[np.argmax(module)],
                            PeakTimeDifference=TIMES[np.argmax(module)]-TIMES[np.argmax(feat)]))
        for a,b in itertools.combinations(relevant[mod],2):
            shared=len(sets[a]&sets[b]);union=len(sets[a]|sets[b])
            overlaps.append(dict(Modality=mod,ModuleA=a,ModuleB=b,Shared=shared,SizeA=len(sets[a]),SizeB=len(sets[b]),
                                 Jaccard=shared/union,OverlapCoefficient=shared/min(len(sets[a]),len(sets[b])),
                                 UniqueA=';'.join(sorted(sets[a]-sets[b])),UniqueB=';'.join(sorted(sets[b]-sets[a])),
                                 FingerprintPearson=cosine(fp.loc[a,metadata['sample']],fp.loc[b,metadata['sample']])) )
    save('09_module_composition_cohesion',pd.DataFrame(composition))
    save('10_module_overlap',pd.DataFrame(overlaps))
    save('11_feature_vs_module_representation',pd.DataFrame(represent))

    # Full-background module scores: conventional correlation and observed/fitted trajectories.
    module_rows=[];lag_summary=[]
    rlabels=fingerprints['RNA'].index.to_numpy();mlabels=fingerprints['MET'].index.to_numpy()
    sample_corr=matrix_similarity(fingerprints['RNA'][metadata['sample']].values,fingerprints['MET'][metadata['sample']].values)
    mr=mutual_rank_matrix(sample_corr,rlabels,mlabels)
    selected_ri=[i for i,v in enumerate(rlabels) if v in relevant['RNA']]
    selected_mi=[i for i,v in enumerate(mlabels) if v in relevant['MET']]
    original_space={}
    for control in ['pooled','Mk1','Mk2']:
        joint=[]
        for mod in ['RNA','MET']:
            for condition in CONDITIONS:
                y=module_response[(control,mod,condition)]
                joint.append(np.column_stack([y,np.diff(y,axis=1)]))
        scaler=StandardScaler().fit(np.concatenate(joint))
        for condition in CONDITIONS:
            r,m=[module_response[(control,mod,condition)] for mod in ['RNA','MET']]
            zero,best,lag=discrete_scores(r,m)
            czero,cbest,clag=continuous_scores(r,m)
            # Every nonzero displacement retains only two measured times in each layer.
            lag_summary.append(dict(ControlStrategy=control,Condition=condition,Pairs=zero.size,
                DiscreteNonzeroFraction=float(np.mean(lag!=0)),DiscreteNearPerfectFraction=float(np.mean(best>.99)),
                ContinuousNonzeroFraction=float(np.mean(clag!=0)),ContinuousNearPerfectFraction=float(np.mean(cbest>.99)),
                SupportedContinuousPairs=0,Reason='Three observed times; minimum support 4; nonzero shifts retain at most two'))
            if control=='pooled':
                saved=discrete[discrete.Condition.eq(condition)].set_index(['TranscriptModule','MetaboliteModule'])
                for i in selected_ri[:3]:
                    for j in selected_mi[:3]:
                        row=saved.loc[(rlabels[i],mlabels[j])]
                        assert np.isclose(row.Similarity_Lag0,zero[i,j]) and np.isclose(row.BestLagSimilarity,best[i,j])
                        # Scalar score parity validates normalization and uneven-step handling.
                        assert np.isclose(_lag_similarity(r[i],m[j],int(lag[i,j]))[0],best[i,j])
                        grid=np.arange(12,49,3.)
                        scalar=_continuous_shift_similarity(grid,np.interp(grid,TIMES,r[i]),np.interp(grid,TIMES,m[j]),float(clag[i,j]))
                        assert np.isclose(scalar[0],cbest[i,j])
            rd=scaler.transform(np.column_stack([r,np.diff(r,axis=1)]))
            md=scaler.transform(np.column_stack([m,np.diff(m,axis=1)]))
            dist=np.linalg.norm(rd[:,None,:]-md[None,:,:],axis=2)
            ranks={name:ordinal_ranks(values,mlabels) for name,values in [
                ('Pearson',sample_corr),('Lag0',zero),('LagBest',best),('ContinuousBest',cbest),('TrajectoryDistance',-dist)]}
            for i in selected_ri:
                for j in selected_mi:
                    module_rows.append(dict(ControlStrategy=control,Condition=condition,TranscriptModule=rlabels[i],MetaboliteModule=mlabels[j],
                        PearsonSamples=sample_corr[i,j],PearsonRank=ranks['Pearson'][i,j],CrossOmicsMR=mr[i,j],
                        Similarity_Lag0=zero[i,j],ZeroLagRank=ranks['Lag0'][i,j],BestLagSimilarity=best[i,j],BestLagSteps=int(lag[i,j]),
                        BestLagTimeMedian=int(lag[i,j])*18,LagTimeDifferences='12;24' if lag[i,j]>0 else '-12;-24' if lag[i,j]<0 else '0;0;0',
                        NAlignedTimepoints=3-abs(int(lag[i,j])),SimilarityGain=best[i,j]-zero[i,j],BestLagRank=ranks['LagBest'][i,j],
                        ContinuousSimilarityLag0=czero[i,j],BestContinuousSimilarity=cbest[i,j],BestContinuousLagTime=int(clag[i,j]),
                        ContinuousGain=cbest[i,j]-czero[i,j],ContinuousRank=ranks['ContinuousBest'][i,j],
                        ContinuousObservedSupport=2 if clag[i,j] else 3,ContinuousOverlapFraction=1-abs(clag[i,j])/36,
                        LagEvidence='Suggestive but limited by temporal resolution' if lag[i,j] else 'No selected nonzero lag; delay not ruled out',
                        OriginalTrajectoryDistance=dist[i,j],OriginalSpaceNeighborRank=ranks['TrajectoryDistance'][i,j],
                        SupportedContinuousLag=False))
            original_space[(control,condition)]=(rd,md,dist)
    save('12_reference_module_associations',pd.DataFrame(module_rows))
    save('13_lag_background_summary',pd.DataFrame(lag_summary))
    save('14_saved_continuous_support_audit',continuous.groupby(['Condition','LagSupportStatus','MinObservedSupport']).size().reset_index(name='Pairs'))

    # Feature-level baselines use identical input samples/features for all methods.
    rx,mx=matrix['RNA'],matrix['MET']
    rids,mids=rx.index.to_numpy(),mx.index.to_numpy()
    ri={base(v):i for i,v in enumerate(rids)};mi={v:i for i,v in enumerate(mids)}
    pcorr=matrix_similarity(rx[metadata['sample']].values,mx[metadata['sample']].values)
    fmr=mutual_rank_matrix(pcorr,rids,mids)
    pranks=ordinal_ranks(pcorr,mids)
    associations=[];retrieval=[]
    predefined=[(g,'M225T2033','Falcarindiol','Experimentally supported pathway membership') for g in FAL] + \
               [(g,m,'PAL','Published same-dataset computational reference') for g in PAL for m in PAL_MET] + \
               [(THT[0],'M316T772','THT/HCAA','Published same-dataset computational reference')]
    exploration=[(g,m,'THT/HCAA','Provisional family association; not a validated gene-product pair')
                 for g in THT for m in ['M316T772']+HCAA if (g,m)!=(THT[0],'M316T772')]
    refpairs=predefined+exploration
    for control in ['pooled','Mk1','Mk2']:
        for ci,condition in enumerate(CONDITIONS):
            r,m=[feature_response[(control,mod,'effect_size')][ci] for mod in ['RNA','MET']]
            # Only reference genes need full metabolite-background rankings.
            gene_idx=sorted({ri[g] for g,_,_,_ in refpairs if g in ri})
            selected_r=r[gene_idx]
            zero,best,lag=discrete_scores(selected_r,m)
            cz,cb,cl=continuous_scores(selected_r,m)
            zrank=ordinal_ranks(zero,mids);brank=ordinal_ranks(best,mids);crank=ordinal_ranks(cb,mids)
            rankmap={idx:k for k,idx in enumerate(gene_idx)}
            for g,f,path,evidence in refpairs:
                if g not in ri or f not in mi:continue
                i,j=ri[g],mi[f];k=rankmap[i]
                rd=feature_response[(control,'RNA','delta')][ci,i];md=feature_response[(control,'MET','delta')][ci,j]
                associations.append(dict(Pathway=path,Gene=g,ExactGeneID=rids[i],Metabolite=f,ReferenceEvidence=evidence,
                    Condition=condition,ControlStrategy=control,PearsonSamples=pcorr[i,j],PearsonRank=pranks[i,j],
                    CrossOmicsMR=fmr[i,j],MRWeightDR25=np.exp(-(fmr[i,j]-1)/25),
                    Similarity_Lag0=zero[k,j],ZeroLagRank=zrank[k,j],BestLagSimilarity=best[k,j],BestLagSteps=int(lag[k,j]),
                    BestLagTimeMedian=int(lag[k,j])*18,BestLagRank=brank[k,j],SimilarityGain=best[k,j]-zero[k,j],
                    NAlignedTimepoints=3-abs(int(lag[k,j])),BestContinuousSimilarity=cb[k,j],BestContinuousLagTime=int(cl[k,j]),
                    ContinuousGain=cb[k,j]-cz[k,j],ContinuousRank=crank[k,j],ContinuousObservedSupport=2 if cl[k,j] else 3,
                    RNA_PeakDeltaTime=TIMES[np.argmax(rd)],MET_PeakDeltaTime=TIMES[np.argmax(md)],
                    ObservedPeakOrderingHours=TIMES[np.argmax(md)]-TIMES[np.argmax(rd)],
                    LagEvidence='Suggestive but limited by temporal resolution' if lag[k,j] else 'No selected nonzero lag; delay not ruled out'))
    ass=pd.DataFrame(associations)
    save('15_feature_associations_and_THT_HCAA',ass)
    for control in ['pooled','Mk1','Mk2']:
        sub=ass[ass.ControlStrategy.eq(control)&~ass.ReferenceEvidence.str.startswith('Provisional')]
        for condition in CONDITIONS:
            ss=sub[sub.Condition.eq(condition)]
            for method,col in [('Pearson','PearsonRank'),('MATE zero lag','ZeroLagRank'),('MATE discrete best lag','BestLagRank'),('MATE continuous raw best','ContinuousRank')]:
                ranks=ss[col]
                retrieval.append(dict(ControlStrategy=control,Condition=condition,Method=method,
                    ReferencePairsRequested=len(predefined),CoveredReferencePairs=len(ss),MetaboliteBackground=len(mids),
                    MeanReciprocalRank=float((1/ranks).mean()),RecallAt10=float((ranks<=10).mean()),
                    RecallAt50=float((ranks<=50).mean()),RecallAt100=float((ranks<=100).mean()),
                    Warning='Only five covered, biologically dependent references; no validated negatives; no precision estimate'))
    save('16_retrieval_comparison',pd.DataFrame(retrieval))

    # Ion-family redundancy: RT is in seconds and exact m/z comes from the source.
    ions=[]
    for group,features in [('PAL provisional ion family',PAL_MET),('HCAA coeluting set',['M284T1010','M285T1011','M162T1011']),
                           ('HCAA RT887 set',['M300T887','M170T887'])]:
        for a,b in itertools.combinations(features,2):
            ions.append(dict(Family=group,FeatureA=a,FeatureB=b,PearsonSamples=cosine(mx.loc[a],mx.loc[b]),
                ExactMzA=raw_met.loc[a,'mzmed'],ExactMzB=raw_met.loc[b,'mzmed'],
                MzDifference=raw_met.loc[b,'mzmed']-raw_met.loc[a,'mzmed'],
                RTASeconds=raw_met.loc[a,'rtmed'],RTBSeconds=raw_met.loc[b,'rtmed'],
                RTDifferenceSeconds=raw_met.loc[b,'rtmed']-raw_met.loc[a,'rtmed'],
                SharedModules=';'.join(sorted(set(memberships.get(('MET',a),[]))&set(memberships.get(('MET',b),[])))),
                Interpretation='Provisional ion family; coelution/correlation do not establish structural identity'))
    save('17_ion_family_redundancy',pd.DataFrame(ions))

    # Annotation and pairwise gene-network organization.
    annotation_file=out/'sources/Solanum_lycopersicum.SL2.50.40.gff3.gz'
    annotation=parse_annotation(annotation_file)
    anno=annotation.set_index('Gene')
    genomic=annotation[annotation.Gene.isin(GENES)].copy()
    genomic['PresentInFiltered']=genomic.Gene.isin(ri)
    genomic['Modules']=genomic.Gene.map(lambda g:';'.join(memberships.get(('RNA',g),[])))
    save('18_reference_genomic_coordinates',genomic.sort_values(['Chromosome','Start']))
    neighborhoods=[]
    for name,refs in [('Falcarindiol',FAL),('THT main cluster',THT+EXTRA_THT[:2])]:
        region=annotation[annotation.Gene.isin(refs)]
        chrom=region.Chromosome.mode().iat[0];lo=region.Start.min();hi=region.End.max()
        region=annotation[annotation.Chromosome.eq(chrom)&annotation.Start.between(lo-10000,hi+10000)].copy()
        region['Region']=name;region['PresentInFiltered']=region.Gene.isin(ri)
        region['ReferenceGene']=region.Gene.isin(refs)
        region['GapFromPreviousGene']=region.Start-region.End.shift()-1
        neighborhoods.append(region)
    save('19_genomic_neighborhoods',pd.concat(neighborhoods,ignore_index=True))
    pairrows=[]
    gene_corr=matrix_similarity(rx.values,rx.values)
    incidence=np.array([[base(f) in {base(s) for s in sets[mid]} for mid in rlabels] for f in rids],dtype=np.int8)
    comembership=(incidence.astype(np.int32)@incidence.astype(np.int32).T)>0
    for name,refs in [('Falcarindiol',FAL),('THT family',THT+EXTRA_THT)]:
        for a,b in itertools.combinations(refs,2):
            ar,br=anno.loc[a],anno.loc[b]
            valid=a in ri and b in ri
            common=sorted(set(memberships.get(('RNA',a),[]))&set(memberships.get(('RNA',b),[])))
            ed=network['RNA'][1]
            edge=ed[((ed.metabolite.map(base)==a)&(ed.gene.map(base)==b))|((ed.metabolite.map(base)==b)&(ed.gene.map(base)==a))]
            mrval=edge.MR.iat[0] if len(edge) else np.nan
            for ci,condition in enumerate(CONDITIONS):
                pairrows.append(dict(Panel=name,GeneA=a,GeneB=b,ChromosomeA=ar.Chromosome,ChromosomeB=br.Chromosome,
                    MidpointDistanceBP=abs((ar.Start+ar.End)/2-(br.Start+br.End)/2) if ar.Chromosome==br.Chromosome else np.nan,
                    BothInFiltered=valid,PearsonSamples=gene_corr[ri[a],ri[b]] if valid else np.nan,
                    MR=mrval,WeightDR25=np.exp(-(mrval-1)/25) if np.isfinite(mrval) else np.nan,
                    RetainedWeightDR25=bool(np.isfinite(mrval) and np.exp(-(mrval-1)/25)>.01),
                    SharedModuleCount=len(common),SharedModules=';'.join(common),Condition=condition,
                    MatchedControlResponsePearson=cosine(feature_response[('Mk1','RNA','effect_size')][ci,ri[a]],
                        feature_response[('Mk1','RNA','effect_size')][ci,ri[b]]) if valid else np.nan))
    save('20_genomic_vs_expression_pairs',pd.DataFrame(pairrows))
    descriptions=annotation[annotation.Gene.isin({base(f) for m in relevant['RNA'] for f in sets[m]})].copy()
    descriptions['Modules']=descriptions.Gene.map(lambda g:';'.join(memberships.get(('RNA',g),[])))
    save('21_relevant_module_gene_annotations',descriptions)

    # Set-level permutations preserve dependence between pairs within each draw.
    permutation_rows=[];null_rows=[]
    all_idx=np.arange(len(rx));means=np.log1p(raw_rna.loc[rids,metadata['sample']].mean(1).values)
    cv=raw_rna.loc[rids,metadata['sample']].std(1).values/(raw_rna.loc[rids,metadata['sample']].mean(1).values+1e-9)
    covariates=StandardScaler().fit_transform(np.column_stack([means,np.log1p(cv)]))
    for panel,refs in [('Falcarindiol',FAL),('THT retained',THT)]:
        ids=[ri[g] for g in refs if g in ri]; n=len(ids);triangle=np.triu_indices(n,1)
        def stat(ii):
            return float(np.median(gene_corr[np.ix_(ii,ii)][triangle])),float(comembership[np.ix_(ii,ii)][triangle].mean())
        observed_stat=stat(ids)
        nearest=[]
        for idx in ids:
            order=np.argsort(np.linalg.norm(covariates-covariates[idx],axis=1))
            nearest.append([v for v in order if v not in ids][:100])
        # Consecutive retained genes are genomic neighborhoods conditional on the filtered panel.
        retained=annotation[annotation.Gene.isin(ri)].sort_values(['Chromosome','Start'])
        windows=[]
        for _,chrom in retained.groupby('Chromosome'):
            v=[ri[g] for g in chrom.Gene]
            windows.extend([v[s:s+n] for s in range(len(v)-n+1) if not set(v[s:s+n])&set(ids)])
        for null in ['random filtered genes','expression/dispersion matched','contiguous retained genes']:
            values=[]
            for it in range(args.permutations):
                if null=='random filtered genes':chosen=rng.choice(np.setdiff1d(all_idx,ids),n,replace=False)
                elif null=='contiguous retained genes':chosen=windows[rng.integers(len(windows))]
                else:
                    chosen=[]
                    for pool in nearest:
                        chosen.append(rng.choice([i for i in pool if i not in chosen]))
                v=stat(chosen);values.append(v)
                null_rows.append(dict(Panel=panel,NullModel=null,Iteration=it,MedianPearson=v[0],ModuleCoMembershipFraction=v[1]))
            values=np.array(values)
            for j,metric in enumerate(['MedianPearson','ModuleCoMembershipFraction']):
                permutation_rows.append(dict(Panel=panel,NullModel=null,Metric=metric,Observed=observed_stat[j],
                    NullMedian=float(np.median(values[:,j])),EffectAboveNullMedian=observed_stat[j]-np.median(values[:,j]),
                    EmpiricalP=(1+np.sum(values[:,j]>=observed_stat[j]))/(args.permutations+1),Permutations=args.permutations,
                    Interpretation='Exploratory set-level test; selected pathway references; correlated tests; no independent validation',
                    NullLimit='Consecutive retained genes, not windows matched for physical span' if null=='contiguous retained genes' else ''))
    permutation_frame=pd.DataFrame(permutation_rows)
    # Benjamini-Hochberg correction across the reported set-level tests.
    p=permutation_frame.EmpiricalP.values;order=np.argsort(p)
    q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    adjusted=np.empty_like(q);adjusted[order]=np.minimum(q,1)
    permutation_frame['BH_Q']=adjusted
    save('22_genomic_set_permutation_summary',permutation_frame)
    save('23_genomic_set_null_distributions',pd.DataFrame(null_rows))

    # Replicate bootstrap, independent between omics; shared resamples within each layer.
    bootrows=[]
    target_r=[g for g in FAL+THT if g in ri];target_m=['M225T2033','M316T772']+HCAA
    for ci,condition in enumerate(CONDITIONS):
        draws={};fallbacks={}
        for mod,features in [('RNA',target_r),('MET',target_m)]:
            mat=matrix[mod].loc[[exact[mod][g] for g in features]]
            ds=[];deltas=[];fallback=[]
            for t in TIMES.astype(int):
                tr=mat.loc[:,metadata.loc[metadata.condition.eq(condition)&metadata.time.eq(t),'sample']].values
                rf=mat.loc[:,metadata.loc[metadata['sample'].str.startswith('Mk1_')&metadata.time.eq(t),'sample']].values
                trb=tr[:,rng.integers(tr.shape[1],size=(args.bootstrap,tr.shape[1]))].transpose(1,0,2)
                rfb=rf[:,rng.integers(rf.shape[1],size=(args.bootstrap,rf.shape[1]))].transpose(1,0,2)
                delta=trb.mean(2)-rfb.mean(2);pooled=(trb.var(2,ddof=1)+rfb.var(2,ddof=1))/2
                d=np.divide(delta,np.sqrt(pooled),out=delta.copy(),where=pooled>0)
                ds.append(d);deltas.append(delta);fallback.append(pooled<=0)
            draws[mod]=(np.stack(ds,axis=2),np.stack(deltas,axis=2))
            fallbacks[mod]=np.stack(fallback,axis=2)
        rb,mb=draws['RNA'][0],draws['MET'][0]
        ran,man=normalize(rb),normalize(mb)
        score=[]
        for lag in [-1,0,1]:
            a,b=(ran[:,:,1:],man[:,:,:-1]) if lag<0 else (ran[:,:,:-1],man[:,:,1:]) if lag>0 else (ran,man)
            score.append(np.einsum('bit,bjt->bij',normalize(a,False),normalize(b,False)))
        bl=np.argmax(np.stack(score),axis=0)-1
        for g,f,_,evidence in refpairs:
            if g not in target_r or f not in target_m:continue
            i,j=target_r.index(g),target_m.index(f)
            lags=bl[:,i,j]
            peaklag=TIMES[np.argmax(draws['MET'][1][:,j],axis=1)]-TIMES[np.argmax(draws['RNA'][1][:,i],axis=1)]
            original=ass[ass.Gene.eq(g)&ass.Metabolite.eq(f)&ass.ControlStrategy.eq('Mk1')&ass.Condition.eq(condition)].iloc[0]
            bootrows.append(dict(Gene=g,Metabolite=f,Condition=condition,ControlStrategy='Mk1',Bootstrap=args.bootstrap,
                OriginalBestLagSteps=original.BestLagSteps,LagMinus1Fraction=float(np.mean(lags==-1)),LagZeroFraction=float(np.mean(lags==0)),
                LagPlus1Fraction=float(np.mean(lags==1)),SameLagFraction=float(np.mean(lags==original.BestLagSteps)),
                DeltaPeakRNALeadFraction=float(np.mean(peaklag>0)),DeltaPeakEqualFraction=float(np.mean(peaklag==0)),
                DeltaPeakMETLeadFraction=float(np.mean(peaklag<0)),RNAZeroVarianceFallbackFraction=fallbacks['RNA'][:,i].mean(),
                METZeroVarianceFallbackFraction=fallbacks['MET'][:,j].mean(),
                Evidence='Unstable or sensitive to resampling' if np.mean(lags==original.BestLagSteps)<.8 else 'Suggestive but limited by temporal resolution',
                Note='Two replicates per cell; bootstrap is discrete and often triggers MATE raw-difference fallback; no population CI claim'))
    save('24_replicate_bootstrap_stability',pd.DataFrame(bootrows))

    # Matched-control feature rankings: background null repeats the same lag search.
    recovery_null=[]
    for ci,condition in enumerate(CONDITIONS):
        ss=ass[ass.ControlStrategy.eq('Mk1')&ass.Condition.eq(condition)&~ass.ReferenceEvidence.str.startswith('Provisional')]
        present=[(ri[row.Gene],mi[row.Metabolite]) for row in ss.itertuples()]
        for method,column in [('Pearson','PearsonRank'),('Zero lag','ZeroLagRank'),('Discrete best lag','BestLagRank'),('Continuous raw best','ContinuousRank')]:
            ranks=ss[column].values;obs=float(np.mean(1/ranks))
            # Permuting metabolite identity uniformly in an already fully searched ranking
            # reproduces best-lag selection for each null partner; repeated M225 is shared.
            vals=[]
            group_ids=list(dict.fromkeys(ss.Metabolite))
            r=feature_response[('Mk1','RNA','effect_size')][ci]
            m=feature_response[('Mk1','MET','effect_size')][ci]
            chosen_genes=list(dict.fromkeys(ss.Gene));idx=[ri[g] for g in chosen_genes]
            if method=='Pearson':rankmat=pranks[idx]
            elif method=='Zero lag':rankmat=ordinal_ranks(discrete_scores(r[idx],m)[0],mids)
            elif method=='Discrete best lag':rankmat=ordinal_ranks(discrete_scores(r[idx],m)[1],mids)
            else:rankmat=ordinal_ranks(continuous_scores(r[idx],m)[1],mids)
            for it in range(args.permutations):
                nullmet=dict(zip(group_ids,rng.choice(len(mids),len(group_ids),replace=False)))
                v=float(np.mean([1/rankmat[chosen_genes.index(row.Gene),nullmet[row.Metabolite]] for row in ss.itertuples()]))
                vals.append(v)
                recovery_null.append(dict(Condition=condition,Method=method,Iteration=it,MRR=v,ObservedMRR=obs))
    nr=pd.DataFrame(recovery_null)
    save('25_reference_retrieval_null_distributions',nr)
    summary=nr.groupby(['Condition','Method']).apply(lambda f:pd.Series(dict(
        ObservedMRR=f.ObservedMRR.iat[0],NullMedianMRR=f.MRR.median(),
        EmpiricalP=(1+(f.MRR>=f.ObservedMRR.iat[0]).sum())/(len(f)+1),
        Interpretation='Reference retrieval versus uniform metabolite identity; not lag-specific significance or validated biological specificity')),
        include_groups=False).reset_index()
    save('26_reference_retrieval_null_summary',summary)

    # Test whether treatment specificity survives the choice of response statistic.
    sensitivity=[];multitreatment=[]
    used_genes=list(dict.fromkeys(g for g,_,_,_ in refpairs if g in ri))
    used_idx=[ri[g] for g in used_genes]
    for control in ['pooled','Mk1','Mk2']:
        for metric in ['effect_size','delta']:
            for ci,condition in enumerate(CONDITIONS):
                r=feature_response[(control,'RNA',metric)][ci,used_idx]
                m=feature_response[(control,'MET',metric)][ci]
                z,b,l=discrete_scores(r,m)
                zr=ordinal_ranks(z,mids);br=ordinal_ranks(b,mids)
                for g,f,path,ref in refpairs:
                    if g not in ri or f not in mi:continue
                    i,j=used_genes.index(g),mi[f]
                    sensitivity.append(dict(ControlStrategy=control,Metric=metric,Condition=condition,Gene=g,Metabolite=f,
                        ReferenceEvidence=ref,SimilarityLag0=z[i,j],ZeroLagRank=zr[i,j],BestLagSimilarity=b[i,j],
                        BestLagSteps=int(l[i,j]),BestLagRank=br[i,j],Gain=b[i,j]-z[i,j]))
            r=feature_response[(control,'RNA',metric)][:,used_idx,:].transpose(1,0,2).reshape(len(used_genes),9)
            m=feature_response[(control,'MET',metric)].transpose(1,0,2).reshape(len(mids),9)
            z=matrix_similarity(r,m);ranks=ordinal_ranks(z,mids)
            for g,f,path,ref in refpairs:
                if g not in ri or f not in mi:continue
                i,j=used_genes.index(g),mi[f]
                multitreatment.append(dict(ControlStrategy=control,Metric=metric,Gene=g,Metabolite=f,
                    ReferenceEvidence=ref,NResponseCells=9,JointResponsePearson=z[i,j],JointResponseRank=ranks[i,j],
                    Interpretation='Joint nine-cell treatment-response baseline; dependent shared controls; no extra measured times'))
    save('27_response_statistic_sensitivity',pd.DataFrame(sensitivity))
    save('28_multiple_treatment_comparison',pd.DataFrame(multitreatment))
    # Examine all available metabolomic replicates without silently excluding values.
    allrep=[]
    for f in METS:
        for condition,source in [('Cf','Cf'),('Ct','Chitin'),('Mz','Mz'),('Mk1','Mock'),('Mk2','Mock')]:
            for t,source_time in [(12,'12hpi' if condition not in ['Mk1','Mk2'] else '2hpi'),(24,'1dpi'),(48,'2dpi')]:
                columns=[f'{source_time}_{source}_{i}'+('.1' if condition=='Mk2' else '') for i in [1,2,3]]
                for i,c in enumerate(columns):
                    if c not in raw_met.columns:continue
                    values=raw_met.loc[f,columns].to_numpy(float)
                    allrep.append(dict(Feature=f,Condition=condition,Time=t,Replicate=i+1,SourceColumn=c,
                        RawIntensity=raw_met.loc[f,c],IncludedInSavedMATE=i<2,AllThreeMean=values.mean(),
                        AllThreeSD=values.std(ddof=1),FirstTwoMean=values[:2].mean(),FirstTwoSD=values[:2].std(ddof=1),
                        SourceMockTimeLabel='2hpi is a confirmed typo for 12hpi' if condition.startswith('Mk') and t==12 else ''))
    save('29_available_metabolomics_replicates',pd.DataFrame(allrep))
    # Formal data retention and scope limitations, including the unused third LC-MS replicate.
    excluded_nodes=[]
    for mod,(nodes,_,_) in network.items():
        missing=set(matrix[mod].index)-set(nodes.label)
        for f in sorted(missing):
            row=matrix[mod].loc[f]
            excluded_nodes.append(dict(Modality=mod,Feature=f,ZeroSampleCount=int((row==0).sum()),
                SourceReason='Upstream remove_zeros=True; any exact zero excludes a feature after z-scoring',
                InAnyModule=any(f in values for values in sets.values())))
    save('30_upstream_feature_exclusions',pd.DataFrame(excluded_nodes,
        columns=['Modality','Feature','ZeroSampleCount','SourceReason','InAnyModule']))
    # Distance/expression association with exact gene-label permutations, not independent pair tests.
    spatial=[]
    for panel,refs in [('Falcarindiol',FAL),('THT retained',THT)]:
        idx=[ri[g] for g in refs];triangle=np.triu_indices(len(idx),1)
        positions=np.array([(anno.loc[g].Start+anno.loc[g].End)/2 for g in refs])
        distance=np.abs(positions[:,None]-positions[None,:])[triangle]
        corr=gene_corr[np.ix_(idx,idx)]
        observed_rho=spearmanr(distance,corr[triangle]).statistic
        null=[]
        for perm in itertools.permutations(range(len(idx))):
            null.append(spearmanr(distance,corr[np.ix_(perm,perm)][triangle]).statistic)
        null=np.asarray(null)
        spatial.append(dict(Panel=panel,Genes=len(idx),PairDistances=len(distance),
            SpearmanDistanceVsExpression=observed_rho,ExactLabelPermutations=len(null),
            EmpiricalOneSidedP=float(np.mean(null<=observed_rho)),
            Interpretation='Exact gene-label test of decreasing coexpression with distance within selected panel; low power; no genome-wide claim'))
    save('31_spatial_expression_permutations',pd.DataFrame(spatial))

    manifest=dict(MATEVersionInCurrentCheckout=__version__,ExactOriginalCLI='Not recorded; recoverable settings audited from output and source',
        Date='2026-11-25',Seed=args.seed,Permutations=args.permutations,Bootstrap=args.bootstrap,
        OriginalRun=dict(Control='pooled Mk1+Mk2',Metric='effect_size',Threshold=.5,Times=TIMES.tolist(),
            TrajectoryModel='linear',ContinuousGridStep=3,ContinuousLagMax=12,ContinuousLagStep=3,
            MinimumObservedSupport=4,MinimumOverlap=.7,MinimumGain=.05,OverlapPenalty=0),
        Confirmations=dict(SourceMock2hLabel='User confirms typo; 12 h',MatchedFungalControl='Mk1; user confirmation 2026-11-25'),
        PrimaryReanalysis='Same saved module fingerprints with Mk1-only reference; no upstream re-clustering',
        InferenceLimits=['Sparse temporal sampling','Same-dataset computational references','No validated negatives',
            'No independent biological replication for pathway validation','Biological matching of RNA/MET replicate numbers unverified',
            'Only DR25 supplied; no decay-rate sensitivity run','No tomato GO enrichment supplied',
            'Historical Heinz SL2.50 coordinates differ from experimental VF36 strain'],
        Sources={'Jeon2020':'https://pmc.ncbi.nlm.nih.gov/articles/PMC6956849/',
                 'MEANtools2025':'https://pmc.ncbi.nlm.nih.gov/articles/PMC12327601/',
                 'GenomeAnnotation':(out/'sources/annotation_url.txt').read_text().strip()},
        SourceHashes={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p)
            for p in list(input_paths.values())+list(database_paths.values())+[data/'new_fungal_pheno.txt',annotation_file,
                Path(__file__),ROOT/'mate/lag.py',ROOT/'mate/fingerprints.py',ROOT/'mate/trajectories.py',ROOT/'mate/lag_support.py']},
        OriginalResultHashes={str(p.relative_to(data)):sha(p) for p in (data/'results').glob('*.csv')})
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Analysis complete:',out,flush=True)


if __name__=='__main__':main()
