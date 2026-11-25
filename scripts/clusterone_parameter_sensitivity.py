#!/usr/bin/env python3
"""Global, unsupervised sensitivity audit using existing corrected MR edges.

Decay rates are varied at the ClusterONE defaults. Each clustering parameter
is then varied separately at DR25; this is not a full factorial optimization.
Pathway references are reported after clustering, never used to select graphs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import io
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
GENES=[f'Solyc12g100{x}' for x in [240,250,260,270]]+[f'Solyc08g068{x}' for x in [790,730,770,780,690,710]]
METS=['M225T2033','M446T648','M316T772','M330T918','M344T1055']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def best_matches(current,reference):
    inv=defaultdict(set)
    for i,s in enumerate(reference):
        for x in s:inv[x].add(i)
    best=[]
    for s in current:
        candidates=set().union(*(inv.get(x,set()) for x in s))
        best.append(max((len(s&reference[i])/len(s|reference[i]) for i in candidates),default=0.))
    return np.array(best)


def render_report(out):
    """Render saved sensitivity fits; this does not rerun or select a network."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=pd.read_csv(out/'global_parameter_metrics.csv')
    refs=pd.read_csv(out/'reference_memberships.csv')
    notes=(out/'sensitivity_methods.txt').read_text()
    evaluation=[]
    for (mod,config),group in refs.groupby(['Modality','Configuration'],sort=False):
        if mod!='RNA':continue
        sets=[set(str(v).split(';')) for v in group.ReferenceFeatures]
        sets=[{g.split('.')[0] for g in s} for s in sets]
        for label,genes in [('Falcarindiol',set(GENES[:4])),('THT',set(GENES[4:]))]:
            hits=[s&genes for s in sets if s&genes]
            evaluation.append(dict(Configuration=config,Panel=label,ReferenceGenes=len(genes),
                CoveredReferenceGenes=len(set().union(*hits)) if hits else 0,
                ModulesWithReferences=len(hits),MaxReferencesInOneModule=max(map(len,hits),default=0),
                AllReferencesInOneModule=any(genes<=s for s in sets)))
    evaluation=pd.DataFrame(evaluation)
    evaluation.to_csv(out/'reference_panel_evaluation.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,6.7))
    for row,mod in enumerate(['RNA','MET']):
        data=metrics[(metrics.Modality==mod)&metrics.Name.isin([f'DR{d}_defaults' for d in [5,10,25,50]])].sort_values('DR')
        for col,(field,ylabel) in enumerate([('Coverage','Network-node coverage'),('MedianSize','Median module size'),('MedianModulePearson','Median within-module Pearson')]):
            ax=axes[row,col];ax.plot(data.DR,data[field],'o-',color='#246c94');ax.set_xscale('log');ax.set_xticks([5,10,25,50],labels=['5','10','25','50'])
            ax.set_xlabel('Decay rate');ax.set_ylabel(ylabel);ax.set_title(mod)
    fig.tight_layout();fig.savefig(out/'decay_rate_tradeoffs.png',dpi=170);plt.close(fig)
    def table(df):return '<div class="table">'+df.to_html(index=False,float_format=lambda x:f'{x:.4g}')+'</div>'
    page='''<!doctype html><html><meta charset="utf-8"><title>ClusterONE parameter sensitivity</title>
<style>body{font:16px system-ui;max-width:1300px;margin:40px auto;padding:20px;line-height:1.5}pre{white-space:pre-wrap}table{font-size:12px;border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}.table{overflow:auto}img{max-width:100%}</style>
<h1>Upstream ClusterONE parameter sensitivity</h1>
<p>28 fits: four decay rates, eight one-at-a-time parameter changes and two edge-order repeats for each omics layer.
The DR25 baseline exactly reproduces all 385 RNA and 45 MET module member sets in the source databases.</p>
<h2>Global trade-offs</h2><img src="decay_rate_tradeoffs.png" alt="Decay rate effects on coverage, size and cohesion">
<p>Lower decay rates give smaller, more cohesive modules. For RNA, DR5 has median size 7 and median cohesion 0.925,
but covers 87.4% of network nodes. DR10 gives size 10, cohesion 0.905 and 94.7% coverage. DR25 gives size 23,
cohesion 0.872 and 96.9% coverage; DR50 gives size 43 and cohesion 0.843. The largest RNA module grows from 18 at DR5 to 166 at DR50.
For MET the median cohesion falls from 0.966 at DR5 to 0.748 at DR50, while coverage rises from 95.2% to 99.4%.</p>
<p>At DR25, increasing minimum density from 0.3 to 0.4 produces smaller RNA modules (median 14 versus 23),
higher cohesion (0.889 versus 0.872) and slightly higher observed coverage (97.4% versus 96.9%).
MET changes similarly: median size 26 versus 36, cohesion 0.867 versus 0.837. Density has substantial effects on member sets;
this setting is a reasonable candidate for further global validation when compact modules are preferred, rather than an established optimum.</p>
<p>Reducing maximum overlap from 0.8 to 0.6 reduces RNA membership redundancy from 2.50 to 2.10 memberships per covered node,
without changing coverage in these runs. MET falls from 1.37 to 1.24. Most retained modules remain close to stored DR25 sets.
Increasing minimum size mainly removes small modules and decreases coverage. Node penalties 1 or 3 shift memberships,
but show no uniformly preferable global result over penalty 2.</p>
<p>The shuffled edge-order runs are close to baseline: RNA mean best-match Jaccard is 0.9969 with 381 exact matches out of 385;
MET has 44 modules instead of 45, with best-match means 1.0000 and 0.9994. These are directional member-set matches,
not one-to-one equivalence or bootstrap stability. Input sampling/noise stability was not estimated.</p>
<h2>Practical interpretation</h2>
<p>Keep the existing DR25 modules for the lag-code comparison so that upstream changes cannot explain the scoring difference.
For a separate compact-module study, DR10 or DR25 with density 0.4 are plausible candidates to evaluate against independent annotations
and resampled input data. They have different coverage/fragmentation trade-offs. Reducing overlap to 0.6 is another way to reduce repeated
memberships without relying on a pathway-specific grouping. Interactions between parameters have not been tested; settings should not be combined on the basis of this one-at-a-time audit alone.</p>
<h2>Pathway references evaluated after clustering</h2>
<p>Falcarindiol and THT genes are reported as biological reference panels after clustering. They did not determine graph weights,
parameters or seed choices. Co-membership is descriptive; a module need not contain every reference gene to be useful,
and forcing an entire panel into one cluster is not an optimization target.</p>'''
    page+='<p>All four falcarindiol genes remain covered in every tested configuration, but no single module contains more than two of them. All six THT reference genes also remain covered; the broadest tested settings place at most three together. These results do not identify a parameter setting that reunites an entire pathway panel, and do not justify selecting parameters solely for that outcome.</p>'
    page+=table(evaluation)
    page+='<p><a href="reference_memberships.csv">All reference-containing modules</a> · <a href="reference_panel_evaluation.csv">Panel summary</a>.</p><h2>Methods and provenance</h2><pre>'+html.escape(notes)+'</pre><h2>All global measurements</h2>'
    page+=table(metrics)
    page+='<p><a href="global_parameter_metrics.csv">Global parameter metrics</a> · <a href="module_cohesion_sizes.csv">Every module size/cohesion</a> · <a href="sensitivity_manifest.json">Provenance and hashes</a>. Per-configuration module tables and Java logs are retained. No source database was modified.</p></html>'
    (out/'report.html').write_text(page)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'data_tomato/lag_audit_2026-11-25/clusterone_sensitivity')
    p.add_argument('--jar',type=Path,default=ROOT.parent/'meantools/cluster_one-1.0.jar')
    p.add_argument('--java',default='/Users/kssingh/anaconda3/envs/meantools/lib/jvm/bin/java')
    p.add_argument('--render-only',action='store_true',help='Render existing saved results without rerunning ClusterONE.')
    args=p.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if args.render_only:
        render_report(out)
        return
    (out/'modules').mkdir(exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    configs=[dict(Name=f'DR{dr}_defaults',DR=dr,Density=.3,Penalty=2.,Overlap=.8,MinSize=3) for dr in [5,10,25,50]]
    for parameter,values in [('Density',[.2,.4]),('Penalty',[1.,3.]),('Overlap',[.6,.9]),('MinSize',[5,10])]:
        for v in values:
            c=dict(Name=f'DR25_{parameter}_{v}',DR=25,Density=.3,Penalty=2.,Overlap=.8,MinSize=3);c[parameter]=v;configs.append(c)
    # Two shuffled edge-order repeats measure order sensitivity, separate from parameter changes.
    for seed in [7,42]:configs.append(dict(Name=f'DR25_order_seed{seed}',DR=25,Density=.3,Penalty=2.,Overlap=.8,MinSize=3,OrderSeed=seed))
    metrics=[];reference_rows=[];module_rows=[];manifest={'Date':'2026-11-25','JARSHA256':sha(args.jar),'Configurations':configs,'Inputs':{},
        'Design':'DR5/10/25/50 baseline; one-at-a-time ClusterONE changes at DR25; two edge-order repeats. No pathway-directed selection.'}
    for mod,db,tablefile in [('RNA','tomato_coex.sqlite','jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv'),
                             ('MET','tomato_coabun.sqlite','jeon2020_fungal_metabolomics_feature_zscaled.csv')]:
        path=ROOT/'data_tomato'/db
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as conn:
            provenance=json.loads(conn.execute('SELECT provenance_json FROM tomato_fungal_MR_provenance').fetchone()[0])
            assert provenance['network_type']=='unimodal' and provenance['ranking']['version']=='distinct-partners-v1'
            labels=pd.read_sql_query('SELECT label FROM tomato_fungal_nodes',conn).label.tolist()
            original=pd.read_sql_query('SELECT Members FROM tomato_fungal_clone_DR_25',conn).Members.str.split().map(set).tolist()
            # Only MRs that can survive the largest requested decay-rate cutoff are needed.
            maximum=1-50*np.log(.01)
            edges=pd.read_sql_query('SELECT metabolite,gene,MR FROM tomato_fungal_MR_edges WHERE MR < ?',conn,params=[maximum])
        matrix=pd.read_csv(ROOT/'data_tomato'/tablefile,index_col=0).loc[labels]
        X=matrix.values;X=X-X.mean(1,keepdims=True);X=X/np.linalg.norm(X,axis=1,keepdims=True)
        correlation=X@X.T;indices={v:i for i,v in enumerate(labels)}
        manifest['Inputs'][mod]={'DBSHA256':sha(path),'Provenance':provenance,'Features':len(labels)}
        baseline=None;edgefiles={}
        with tempfile.TemporaryDirectory(prefix='mate_clusterone_',dir='/private/tmp') as tmp:
            for dr in [5,10,25,50]:
                weights=np.exp(-(edges.MR.values-1)/dr);keep=weights>.01
                df=edges.loc[keep,['metabolite','gene']].copy();df['weight']=weights[keep]
                f=Path(tmp)/f'DR{dr}.txt';df.to_csv(f,sep=' ',header=False,index=False);edgefiles[dr]=(f,len(df),set(df.metabolite)|set(df.gene))
            for config in configs:
                name=mod+'_'+config['Name'];target=out/'modules'/f'{name}.csv';log=out/'logs'/f'{name}.txt'
                if target.exists():raise SystemExit('Refusing to overwrite completed sensitivity: '+str(target))
                edgefile,nedge,active=edgefiles[config['DR']]
                if 'OrderSeed' in config:
                    content=pd.read_csv(edgefile,sep=' ',header=None)
                    edgefile=Path(tmp)/f'order{config["OrderSeed"]}.txt'
                    content.sample(frac=1,random_state=config['OrderSeed']).to_csv(edgefile,sep=' ',header=False,index=False)
                command=[args.java,'-Xmx2g','-jar',str(args.jar),str(edgefile),'-F','csv',
                    '--min-density',str(config['Density']),'--penalty',str(config['Penalty']),
                    '--max-overlap',str(config['Overlap']),'--min-size',str(config['MinSize'])]
                started=time.monotonic()
                with target.open('w') as stream:
                    result=subprocess.run(command,stdout=stream,stderr=subprocess.PIPE,text=True,timeout=300)
                log.write_text(result.stderr)
                if result.returncode:raise RuntimeError(result.stderr[-2000:])
                modules=pd.read_csv(target);sets=modules.Members.fillna('').str.split().map(set).tolist()
                if config['Name']=='DR25_defaults':baseline=sets
                covered=set().union(*sets) if sets else set();sizes=np.array([len(s) for s in sets])
                cohesion=[];negative=[];inv=defaultdict(list)
                for i,s in enumerate(sets):
                    ix=[indices[v] for v in s];c=correlation[np.ix_(ix,ix)];tri=c[np.triu_indices(len(ix),1)]
                    cohesion.append(float(np.median(tri)) if len(tri) else np.nan)
                    negative.append(float(np.mean(tri<0)) if len(tri) else np.nan)
                    for v in s:inv[v].append(i)
                    refs=sorted([v for v in s if v.split('.')[0] in GENES or v in METS])
                    if refs:reference_rows.append(dict(Modality=mod,Configuration=config['Name'],DR=config['DR'],Cluster=i+1,Size=len(s),ReferenceFeatures=';'.join(refs)))
                    module_rows.append(dict(Modality=mod,Configuration=config['Name'],Cluster=i+1,Size=len(s),MedianPearson=cohesion[-1]))
                overlap=Counter()
                for ids in inv.values():overlap.update(itertools.combinations(ids,2))
                jaccards=[shared/(sizes[a]+sizes[b]-shared) for (a,b),shared in overlap.items()]
                comparison=best_matches(sets,original)
                metrics.append(dict(Modality=mod,**config,WeightedEdges=nedge,ActiveGraphNodes=len(active),NetworkNodes=len(labels),Modules=len(sets),
                    CoveredNodes=len(covered),Coverage=len(covered)/len(labels),CoverageOfActiveNodes=len(covered)/len(active),
                    MedianSize=float(np.median(sizes)) if len(sizes) else np.nan,MaxSize=int(sizes.max()) if len(sizes) else 0,
                    MembershipsPerCoveredNode=float(sizes.sum()/len(covered)) if covered else np.nan,
                    MedianModulePearson=float(np.nanmedian(cohesion)) if cohesion else np.nan,
                    MedianNegativePairFraction=float(np.nanmedian(negative)) if negative else np.nan,
                    OverlappingModulePairs=len(overlap),MedianJaccardAmongOverlapping=float(np.median(jaccards)) if jaccards else 0.,
                    MeanBestJaccardToStoredDR25=float(comparison.mean()) if len(comparison) else 0.,
                    ExactMatchesToStoredDR25=int(np.sum(comparison==1)),Seconds=time.monotonic()-started))
                pd.DataFrame(metrics).to_csv(out/'global_parameter_metrics.csv',index=False)
                pd.DataFrame(reference_rows).to_csv(out/'reference_memberships.csv',index=False)
                print(name,'modules',len(sets),'coverage',round(len(covered)/len(labels),3),'seconds',round(time.monotonic()-started,2),flush=True)
        assert sha(path)==manifest['Inputs'][mod]['DBSHA256'],'Source database changed'
    pd.DataFrame(module_rows).to_csv(out/'module_cohesion_sizes.csv',index=False)
    metrics=pd.DataFrame(metrics)
    (out/'sensitivity_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    notes="""ClusterONE sensitivity, 2026-11-25

Corrected unimodal mutual ranks were read from the supplied SQLite databases.
Weights were regenerated as exp(-(MR-1)/DR), retaining strictly weight>0.01.
ClusterONE 1.0 defaults were verified from its bundled bytecode: weighted density
0.3, node penalty 2, overlap threshold 0.8, minimum size 3. Defaults are specified
explicitly. Other defaults, including the matching-score overlap definition,
seed generation and merge method, were left unchanged. Maximum overlap here is
ClusterONE's own parameter; it is not necessarily a Jaccard threshold.

This is a structured local sensitivity analysis: four decay rates at baseline,
then one-at-a-time clustering changes at DR25, plus two edge-order repeats.
It is not a full factorial grid or a globally optimized parameter selection.
Coverage includes all network nodes, with active-node coverage reported separately.
Cohesion is median within-module Pearson across the original 30 samples.
Redundancy counts repeated memberships and member-set overlaps. Stability uses
each new module's best Jaccard match to stored DR25 modules (directional, possibly
many-to-one), plus order sensitivity; it is not bootstrap stability of the input.

Pathway references were inspected only after fitting. No configuration is chosen
solely to reunite the four falcarindiol genes. A low-density setting can improve
coverage while increasing module size and redundancy; a high-density setting can
favor compact modules while excluding genes. No universal optimum is implied.
"""
    (out/'sensitivity_methods.txt').write_text(notes)
    render_report(out)
    print('Sensitivity complete:',out/'report.html',flush=True)


if __name__=='__main__':main()
