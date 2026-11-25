#!/usr/bin/env python3
"""Render publication-quality validation figures and a linked scientific report.

Run after validate_tomato_results.py and the isolated matched-Mk1 delta run.
No source inputs or production MATE results are modified.
"""
import argparse
import html
import itertools
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mate-validation-mpl')
os.environ.setdefault('NUMBA_CACHE_DIR','/private/tmp/mate-validation-numba')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate_tomato_results import (ROOT, TIMES, TCOLS, CONDITIONS, FAL, PAL, THT, EXTRA_THT,
    METS, PAL_MET, HCAA, COLORS, GENES, normalize, cosine, base, ordinal_ranks, discrete_scores, continuous_scores, sha)


def mid(identifier):
    return identifier.split('::')[0]+' '+str(int(re.search(r'cluster(\d+)',identifier).group(1)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'data_tomato/validation_2026-11-25')
    parser.add_argument('--skip-umap',action='store_true')
    parser.add_argument('--reuse-embeddings',action='store_true',help='Reuse the saved five embedding configurations for layout-only rerendering.')
    args=parser.parse_args()
    out=args.output_dir.resolve();data=ROOT/'data_tomato';tab=out/'tables'
    tables={p.stem:pd.read_csv(p) for p in tab.glob('*.csv')}
    def table(prefix):return next(v for k,v in tables.items() if k.startswith(prefix+'_'))
    def save_table(name,df):
        df.to_csv(tab/(name+'.csv'),index=False);tables[name]=df
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    figures=[]
    def save_fig(fig,name,caption):
        fig.savefig(out/'figures'/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(out/'figures'/(name+'.png'),dpi=220,bbox_inches='tight')
        figures.append(dict(Name=name,Caption=caption,PDF='figures/'+name+'.pdf',PNG='figures/'+name+'.png'))
        plt.close(fig);print('Saved',name,flush=True)
    recovery=table('04');membership=table('05');composition=table('09');overlap=table('10')
    trajectories=table('08');assoc=table('15');sensitivity=table('27');pairs=table('12')
    fp={mod:pd.read_csv(data/f'results/MATE_{mod}_global_fingerprints.csv').set_index('ID') for mod in ['RNA','MET']}
    mods={mod:pd.read_csv(data/f'results/MATE_{mod}_modules.csv') for mod in fp}
    md=pd.read_csv(data/'new_fungal_pheno.txt')
    matrix={'RNA':pd.read_csv(data/'jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv',index_col=0),
            'MET':pd.read_csv(data/'jeon2020_fungal_metabolomics_feature_zscaled.csv',index_col=0)}
    sets={row.ID:set(row.Members.split()) for mod in mods for row in mods[mod].itertuples()}
    relevant={mod:composition.loc[composition.Modality.eq(mod),'Module'].tolist() for mod in fp}
    def paths(module):
        return set(composition.set_index('Module').loc[module,'ReferencePathways'].split(';')) if module in composition.Module.values else set()
    def color(module):
        pp=paths(module)
        return COLORS[next(iter(pp))] if len(pp)==1 else '#595959'

    # Validate every saved score against the independently vectorized scorer.
    scoreaudit=[]
    original_desc={mod:pd.read_csv(data/f'results/MATE_{mod}_trajectory_descriptors.csv') for mod in fp}
    old_discrete=pd.read_csv(data/'results/MATE_cross_omics_lag_all_pairs.csv')
    old_cont=pd.read_csv(data/'results/MATE_continuous_lag_all_pairs.csv')
    fullindex=pd.MultiIndex.from_product([fp['RNA'].index,fp['MET'].index])
    for condition in CONDITIONS:
        r,m=[original_desc[mod][original_desc[mod].Condition.eq(condition)].set_index('ID').loc[fp[mod].index,TCOLS].values for mod in fp]
        for label,frame,scorefunc,zero_col,best_col,lag_col in [
            ('Discrete',old_discrete,discrete_scores,'Similarity_Lag0','BestLagSimilarity','BestLagSteps'),
            ('Continuous',old_cont,continuous_scores,'ContinuousSimilarity_Lag0','BestContinuousSimilarity','BestContinuousLagTime')]:
            z,b,l=scorefunc(r,m)
            saved=frame[frame.Condition.eq(condition)].set_index(['TranscriptModule','MetaboliteModule']).reindex(fullindex)
            zv=saved[zero_col].values.reshape(z.shape);bv=saved[best_col].values.reshape(b.shape);lv=saved[lag_col].values.reshape(l.shape)
            assert np.allclose(z,zv,atol=1e-10) and np.allclose(b,bv,atol=1e-10)
            scoreaudit.append(dict(Method=label,Condition=condition,Pairs=z.size,MaxZeroScoreResidual=np.max(np.abs(z-zv)),
                MaxBestScoreResidual=np.max(np.abs(b-bv)),BestLagDirectionAgreement=np.mean(l==lv),
                Note='Lag discrepancies at machine-precision ties are reported, not treated as distinct evidence'))
    save_table('32_full_saved_score_reconstruction',pd.DataFrame(scoreaudit))

    # Independently record the complete matched-control delta rerun.
    actual={mod:pd.read_csv(out/f'matched_Mk1_delta_run/Mk1_delta_{mod}_trajectory_descriptors.csv') for mod in fp}
    matched_pairs=pd.read_csv(out/'matched_Mk1_delta_run/Mk1_delta_cross_omics_lag_all_pairs.csv')
    rr=matched_pairs[matched_pairs.TranscriptModule.isin(relevant['RNA'])&matched_pairs.MetaboliteModule.isin(relevant['MET'])].copy()
    rr['Run']='Full MATE rerun; Mk1 controls; delta; 24 samples; fingerprints refitted on retained samples'
    rr['ZeroLagPartnerRank']=matched_pairs.groupby(['Condition','TranscriptModule']).Similarity_Lag0.rank(ascending=False,method='min').loc[rr.index]
    rr['BestLagPartnerRank']=matched_pairs.groupby(['Condition','TranscriptModule']).BestLagSimilarity.rank(ascending=False,method='min').loc[rr.index]
    save_table('33_actual_matched_Mk1_delta_module_pairs',rr)
    # The run recalculates fingerprints; the earlier sensitivity isolates reference choice only.
    concat=pd.concat([actual[m].assign(Modality=m) for m in fp],ignore_index=True)
    cols=TCOLS+['TransitionStat_T1_to_T2','TransitionStat_T2_to_T3']
    X=StandardScaler().fit_transform(concat[cols].values)
    pcs=PCA(n_components=2).fit_transform(X)
    embeddings=[];embedding_pairs=[];coords_default=None
    configurations=[(42,15),(7,15),(101,15),(42,5),(42,30)]
    if args.skip_umap:configurations=[]
    else:import umap
    cached=pd.read_csv(tab/'34_matched_delta_embedding_coordinates.csv') if args.reuse_embeddings else None
    for seed,neighbors in configurations:
        if cached is not None:
            stored=cached[cached.Seed.eq(seed)&cached.Neighbors.eq(neighbors)]
            assert stored.StateID.tolist()==concat.StateID.tolist(), 'Cached embedding inputs differ'
            xy=stored[['UMAP1','UMAP2']].values
        else:
            xy=umap.UMAP(n_components=2,n_neighbors=neighbors,min_dist=.1,random_state=seed,n_jobs=1).fit_transform(X)
        if (seed,neighbors)==(42,15):coords_default=xy
        for i,row in concat.iterrows():
            embeddings.append(dict(StateID=row.StateID,Module=row.ID,Condition=row.Condition,Modality=row.Modality,
                Seed=seed,Neighbors=neighbors,MinDist=.1,UMAP1=xy[i,0],UMAP2=xy[i,1],PC1=pcs[i,0],PC2=pcs[i,1],
                Input='Full Mk1 delta rerun; observed responses and transitions; five scaled columns with rank at most three'))
        for condition in CONDITIONS:
            ridx=np.flatnonzero(concat.Modality.eq('RNA')&concat.Condition.eq(condition));midx=np.flatnonzero(concat.Modality.eq('MET')&concat.Condition.eq(condition))
            distance=np.linalg.norm(X[ridx,None,:]-X[None,midx,:],axis=2)
            udistance=np.linalg.norm(xy[ridx,None,:]-xy[None,midx,:],axis=2)
            pdistance=np.linalg.norm(pcs[ridx,None,:]-pcs[None,midx,:],axis=2)
            ranks=ordinal_ranks(-distance,concat.iloc[midx].ID.values)
            uranks=ordinal_ranks(-udistance,concat.iloc[midx].ID.values)
            pranks=ordinal_ranks(-pdistance,concat.iloc[midx].ID.values)
            for a,i in enumerate(ridx):
                if concat.iloc[i].ID not in relevant['RNA']:continue
                for b,j in enumerate(midx):
                    if concat.iloc[j].ID not in relevant['MET']:continue
                    embedding_pairs.append(dict(Condition=condition,TranscriptModule=concat.iloc[i].ID,MetaboliteModule=concat.iloc[j].ID,
                        Seed=seed,Neighbors=neighbors,OriginalSpaceDistance=distance[a,b],OriginalSpaceRank=ranks[a,b],
                        UMAPDistance=udistance[a,b],UMAPRank=uranks[a,b],PCADistance=pdistance[a,b],PCARank=pranks[a,b]))
        print('Embedding stability',seed,neighbors,flush=True)
    if embeddings:
        save_table('34_matched_delta_embedding_coordinates',pd.DataFrame(embeddings))
        ep=pd.DataFrame(embedding_pairs)
        save_table('35_embedding_pair_stability',ep)
        stable=ep.groupby(['Condition','TranscriptModule','MetaboliteModule']).agg(
            OriginalSpaceRank=('OriginalSpaceRank','first'),PCARank=('PCARank','first'),
            MinimumUMAPRank=('UMAPRank','min'),MaximumUMAPRank=('UMAPRank','max'),
            MedianUMAPRank=('UMAPRank','median'),Configurations=('Seed','size')).reset_index()
        save_table('43_embedding_stability_summary',stable)
    pairpath=[]
    f=trajectories[(trajectories.ControlStrategy=='Mk1')&trajectories.Modality.eq('MET')]
    for a,b in itertools.combinations(['M225T2033','M446T648','M316T772','M330T918','M344T1055'],2):
        aa=f[f.Feature.eq(a)].sort_values(['Condition','Time']);bb=f[f.Feature.eq(b)].sort_values(['Condition','Time'])
        for condition in CONDITIONS+['All treatments (9 cells)']:
            av=aa.ResponseDeltaZ.values if condition.startswith('All') else aa[aa.Condition.eq(condition)].ResponseDeltaZ.values
            bv=bb.ResponseDeltaZ.values if condition.startswith('All') else bb[bb.Condition.eq(condition)].ResponseDeltaZ.values
            pairpath.append(dict(FeatureA=a,FeatureB=b,Condition=condition,DeltaResponsePearson=cosine(av,bv),
                MeasuredResponseCells=len(av),Warning='Three-point similarities have low specificity; nine cells share controls'))
    save_table('36_pathway_specificity_challenges',pd.DataFrame(pairpath))

    # 1. Gene organization plus actual co-membership; no distances inferred from IDs.
    genomic=table('18');neighborhood=table('19')
    fig=plt.figure(figsize=(15,10));gs=fig.add_gridspec(3,1,height_ratios=[1,1,2.4],hspace=.75)
    for ax,panel,genes in [(fig.add_subplot(gs[0]),'Falcarindiol',FAL),
                          (fig.add_subplot(gs[1]),'THT main cluster',THT+EXTRA_THT[:2])]:
        sub=genomic[genomic.Gene.isin(genes)].sort_values('Start');origin=sub.Start.min()
        for i,row in enumerate(sub.itertuples()):
            x=(row.Start-origin)/1000;w=(row.End-row.Start+1)/1000
            start,end=(x,x+w) if row.Strand=='+' else (x+w,x)
            c=COLORS['Falcarindiol' if panel=='Falcarindiol' else 'THT/HCAA'] if row.PresentInFiltered else '#bbbbbb'
            ax.add_patch(FancyArrowPatch((start,0),(end,0),arrowstyle='-|>',mutation_scale=13,color=c,lw=3))
            ax.text(x+w/2,.25 if i%2==0 else -.35,row.Gene.replace('Solyc',''),ha='center',fontsize=8)
        ax.set(xlim=(-2,(sub.End.max()-origin)/1000+2),ylim=(-.7,.65),yticks=[],xlabel=f'kb from {int(origin):,} bp on chromosome {sub.Chromosome.iat[0]} (SL2.50)',title=panel)
        ax.axhline(0,color='#aaa',lw=.5,zorder=0)
    ax=fig.add_subplot(gs[2]);g=FAL+THT+EXTRA_THT
    m=relevant['RNA'];inc=np.array([[any(base(v)==gene for v in sets[module]) for module in m] for gene in g])
    ax.imshow(inc,aspect='auto',cmap=ListedColormap(['#f2f2f2','#394a5a']),vmin=0,vmax=1)
    ax.set(yticks=range(len(g)),yticklabels=g,xticks=range(len(m)),xticklabels=[mid(i) for i in m],title='Expression-based module membership; gray genes above were excluded from the input')
    ax.tick_params(axis='x',rotation=55,labelsize=7);ax.tick_params(axis='y',labelsize=8)
    save_fig(fig,'01_genomic_and_module_organization','Coordinates: Ensembl Plants 40, SL2.50/ITAG2.4, 1-based inclusive. Historical gene models include short 240/260 models. Gray arrows denote input exclusion. Solyc08g006730 is at ~1.29 Mb on chromosome 8, outside the ~57.82–57.91 Mb THT region; family function is unverified here. Membership is from the supplied DR25 graphs.')

    # 2. Observed replicate heatmap.
    genes=[g for g in FAL+THT if recovery.set_index('Feature').loc[g,'PresentInFilteredInput']]
    features=genes+METS
    sample_order=[]
    for group in ['Mk1','Mk2','Cf','Ct','Mz']:
        sample_order.extend([f'{group}_{int(t)}h_{r}' for t in TIMES for r in [1,2]])
    z=np.array([matrix['RNA' if g.startswith('Solyc') else 'MET'].loc[
        next(i for i in matrix['RNA'].index if base(i)==g) if g.startswith('Solyc') else g,sample_order].values for g in features])
    fig,ax=plt.subplots(figsize=(14,11));im=ax.imshow(z,aspect='auto',cmap='RdBu_r',vmin=-3,vmax=3)
    ax.set(yticks=range(len(features)),yticklabels=features,xticks=range(30),xticklabels=sample_order,
           title='Observed feature-wise standardized measurements; biological replicates retained')
    ax.tick_params(axis='x',rotation=90,labelsize=7)
    for x in [5.5,11.5,17.5,23.5]:ax.axvline(x,color='black',lw=1)
    ax.axhline(len(genes)-.5,color='black',lw=1)
    fig.colorbar(im,ax=ax,label='Feature z-score',shrink=.65);fig.tight_layout()
    save_fig(fig,'02_observed_replicate_heatmap','Each row is standardized within a feature across the 30 supplied samples. RNA and LC-MS units are not directly comparable. Mk2 was included in the original reference but is not the matched fungal mock.')

    # 3. Observed mean contrasts, preserving actual unequal time intervals.
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    gene_colors=['#245f99','#5b87b1','#299482','#983f6f']
    for j,condition in enumerate(CONDITIONS):
        for row,fs in [(0,FAL),(1,['M225T2033','M316T772','M446T648'])]:
            ax=axes[row,j]
            for k,g in enumerate(fs):
                mod='RNA' if g.startswith('Solyc') else 'MET'
                identifier=next(i for i in matrix[mod].index if base(i)==g)
                delta=[];err=[]
                for t in TIMES.astype(int):
                    tr=matrix[mod].loc[identifier,md.loc[md.condition.eq(condition)&md.time.eq(t),'sample']].values
                    rf=matrix[mod].loc[identifier,[f'Mk1_{t}h_1',f'Mk1_{t}h_2']].values
                    delta.append(tr.mean()-rf.mean());err.append(np.sqrt(tr.var(ddof=1)/2+rf.var(ddof=1)/2))
                ax.errorbar(TIMES,delta,yerr=err,marker='o',lw=1.5,capsize=2,
                    color=gene_colors[k] if row==0 else [COLORS['Falcarindiol'],COLORS['THT/HCAA'],COLORS['PAL']][k],
                    label=g.replace('Solyc12g100','gene '))
            ax.axhline(0,color='#999',lw=.6);ax.set(xticks=TIMES,title=condition+' vs matched Mk1',xlabel='Hours after elicitation',ylabel='Treatment − Mk1 mean (feature z units)')
            ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig,'03_observed_reference_trajectories','Points are measured 12/24/48 h contrasts; lines only connect observations. Error bars are propagated SEM from two treatment and two Mk1 measurements. They are descriptive uncertainty, not confidence intervals for biochemical delays. Negative values indicate lower abundance than the matched mock.')

    # 4. Formal MATE effect-size transition labels.
    fig,ax=plt.subplots(figsize=(11,11))
    states=[];labels=[]
    for g in features:
        row=[];text=[]
        for condition in CONDITIONS:
            sub=trajectories[(trajectories.Feature==g)&(trajectories.Condition==condition)&(trajectories.ControlStrategy=='Mk1')].sort_values('Time')
            values=np.diff(sub.ResponseEffectSize.values)
            row.extend([1 if v>.5 else -1 if v<-.5 else 0 for v in values])
            text.extend(['UP' if v>.5 else 'DOWN' if v<-.5 else 'FLAT' for v in values])
        states.append(row);labels.append(text)
    ax.imshow(states,cmap=ListedColormap(['#3b76af','#eeeeee','#d16b43']),vmin=-1,vmax=1,aspect='auto')
    ax.set(yticks=range(len(features)),yticklabels=features,xticks=range(6),
        xticklabels=[c+'\n'+t for c in CONDITIONS for t in ['12→24','24→48']],title='Formal transitions in standardized effect size (threshold ±0.5)')
    for y,rrr in enumerate(labels):
        for x,value in enumerate(rrr):ax.text(x,y,value,ha='center',va='center',fontsize=7)
    fig.tight_layout()
    save_fig(fig,'04_formal_transition_states','Classes use MATE’s implemented threshold on changes in standardized treatment response. They do not classify raw abundance changes. The separate delta rerun uses its own ±0.1 threshold; these classifications must not be interchanged.')

    # 5. THT associations under two different response statistics.
    hfeatures=['M316T772']+HCAA
    fig,axes=plt.subplots(2,3,figsize=(17,9))
    for row,metric in enumerate(['effect_size','delta']):
        for j,condition in enumerate(CONDITIONS):
            sub=sensitivity[(sensitivity.ControlStrategy=='Mk1')&(sensitivity.Metric==metric)&sensitivity.Condition.eq(condition)]
            z=sub.pivot(index='Gene',columns='Metabolite',values='SimilarityLag0').reindex(index=THT,columns=hfeatures)
            im=axes[row,j].imshow(z,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
            axes[row,j].set(yticks=range(6),yticklabels=[g.replace('Solyc08g','') for g in THT],xticks=range(9),xticklabels=hfeatures,
                title=f'{condition} | '+('standardized effect' if row==0 else 'mean difference'))
            axes[row,j].tick_params(axis='x',rotation=75,labelsize=7)
    fig.subplots_adjust(bottom=.18,hspace=.65,right=.88)
    cax=fig.add_axes([.91,.24,.015,.55])
    fig.colorbar(im,cax=cax,label='Zero-lag centered cosine (= Pearson on three responses)')
    save_fig(fig,'05_THT_HCAA_response_sensitivity','Six retained THT-panel genes versus the published M316T772 feature and eight provisional HCAA features. Scores are descriptive three-response similarities. Different colors between rows demonstrate statistic sensitivity; they do not establish enzyme substrate specificity.')

    # 6. Similarity and optimization gains at individual-feature resolution.
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    for j,condition in enumerate(CONDITIONS):
        sub=assoc[assoc.ControlStrategy.eq('Mk1')&assoc.Condition.eq(condition)]
        for row,(col,limit) in enumerate([('Similarity_Lag0',(-1,1)),('SimilarityGain',(0,2))]):
            z=sub.pivot(index='Gene',columns='Metabolite',values=col).reindex(index=FAL+THT,columns=['M225T2033','M316T772']+HCAA)
            im=axes[row,j].imshow(z,cmap='RdBu_r' if row==0 else 'magma',vmin=limit[0],vmax=limit[1],aspect='auto')
            axes[row,j].set(yticks=range(10),yticklabels=[g.replace('Solyc','') for g in FAL+THT],xticks=range(10),
                xticklabels=['M225T2033','M316T772']+HCAA,title=condition+(' | zero lag' if row==0 else ' | best-lag gain'))
            axes[row,j].tick_params(axis='x',rotation=75,labelsize=7)
            fig.colorbar(im,ax=axes[row,j],shrink=.65)
    fig.tight_layout()
    save_fig(fig,'06_zero_lag_and_similarity_gain','Matched Mk1 effect-size trajectories. Blank cells were not predefined gene–metabolite references. A positive gain is expected when maximizing across lags and is not a significance test. A nonzero discrete shift retains only two measured positions per layer.')

    # 7. Prioritized module connections from the actual delta rerun.
    selected_edges=rr[(rr.Similarity_Lag0>=.9)&(rr.ZeroLagPartnerRank<=5)].copy()
    save_table('37_prioritized_module_network_edges',selected_edges)
    fig,ax=plt.subplots(figsize=(16,11));nodepos={}
    for x,mod in [(0,'RNA'),(1,'MET')]:
        for k,module in enumerate(relevant[mod]):nodepos[module]=(x,1-k/max(1,len(relevant[mod])-1))
    condcolors={'Cf':'#2c8a71','Ct':'#bd8a1d','Mz':'#3f72b5'}
    for edge in selected_edges.itertuples():
        a,b=nodepos[edge.TranscriptModule],nodepos[edge.MetaboliteModule]
        ax.plot([a[0],b[0]],[a[1],b[1]],color=condcolors[edge.Condition],alpha=.3,lw=1)
    for module,(x,y) in nodepos.items():
        ax.scatter(x,y,s=70+len(sets[module])*2,color=color(module),edgecolor='white',zorder=3)
        genes=composition.set_index('Module').loc[module,'ReferenceFeatures'].replace('Solyc12g100','').replace('Solyc08g068','')
        label=mid(module)+' | '+genes
        ax.text(x-.02 if x==0 else x+.02,y,label,ha='right' if x==0 else 'left',va='center',fontsize=7)
    ax.set(xlim=(-.85,1.85),ylim=(-.05,1.1),title='Matched-control delta rerun: reference-bearing module links')
    ax.axis('off');ax.legend(handles=[Line2D([0],[0],color=c,label=k) for k,c in condcolors.items()],loc='upper center',ncol=3)
    save_fig(fig,'07_prioritized_cross_omics_module_network','Edges have zero-lag similarity ≥0.9 and rank ≤5 among all 45 metabolite modules for that RNA module/condition in the full Mk1 delta rerun. Gray nodes contain references from more than one pathway. This visualization is a prioritized association network, not biochemical validation or a lag-supported network.')

    # 8. PCA and UMAP of the actual matched delta run.
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for ax,coords,title in [(axes[0],pcs,'PCA'),(axes[1],coords_default,'UMAP (seed 42; neighbors 15)')]:
        if coords is None:ax.text(.5,.5,'UMAP not requested',ha='center');continue
        ax.scatter(coords[:,0],coords[:,1],s=9,c='#dddddd',alpha=.35)
        for mod,marker in [('RNA','s'),('MET','o')]:
            for i,row in concat.iterrows():
                if row.Modality!=mod or row.ID not in relevant[mod]:continue
                ax.scatter(coords[i,0],coords[i,1],s=40,marker=marker,color=color(row.ID),alpha=.75,edgecolor='white',lw=.3)
                if row.Condition=='Cf' and row.ID in ['RNA::cluster008_DR_25_8','RNA::cluster228_DR_25_228','MET::cluster007_DR_25_7','MET::cluster011_DR_25_11','MET::cluster043_DR_25_43']:
                    ax.annotate(mid(row.ID),(coords[i,0],coords[i,1]),fontsize=7,xytext=(3,3),textcoords='offset points')
        ax.set(title=title,xlabel='Component 1',ylabel='Component 2')
    handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor=c,label=p,markersize=7) for p,c in COLORS.items()]
    handles+=[Line2D([0],[0],marker='s',color='w',markerfacecolor='#595959',label='Shared pathway module',markersize=7)]
    fig.legend(handles=handles,loc='lower center',ncol=4);fig.subplots_adjust(bottom=.17)
    save_fig(fig,'08_matched_control_joint_embeddings','Observed delta responses and their two transitions were standardized jointly. There are five columns but at most three independent dimensions. Squares are RNA modules, circles are metabolite modules, and highlighted points carry predefined references. Conditions were not used as embedding inputs. Two-dimensional proximity is supplementary to original-space distances and the five-configuration stability table.')

    # 9. Module redundancy.
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,mod in zip(axes,['RNA','MET']):
        labels=relevant[mod];z=np.eye(len(labels))
        for row in overlap[overlap.Modality.eq(mod)].itertuples():
            a,b=labels.index(row.ModuleA),labels.index(row.ModuleB);z[a,b]=z[b,a]=row.Jaccard
        im=ax.imshow(z,cmap='viridis',vmin=0,vmax=1)
        ax.set(xticks=range(len(labels)),xticklabels=[mid(i) for i in labels],yticks=range(len(labels)),
            yticklabels=[mid(i) for i in labels],title=mod+' member-set Jaccard')
        ax.tick_params(axis='x',rotation=75,labelsize=7);ax.tick_params(axis='y',labelsize=7)
    fig.subplots_adjust(bottom=.22,wspace=.35,right=.88)
    cax=fig.add_axes([.91,.27,.015,.58]);fig.colorbar(im,cax=cax,label='Jaccard overlap')
    save_fig(fig,'09_module_overlap_redundancy','Each module is counted as a member set; shared genes/ions do not represent independent pathway recoveries. MET 36 is contained in MET 3 (overlap coefficient 1). Near-identical fingerprints can accompany substantial module overlap.')

    # 10. Reference rankings with a fixed metabolite background.
    fig,axes=plt.subplots(1,3,figsize=(16,5),sharey=True)
    ref=assoc[(assoc.ControlStrategy=='Mk1')&~assoc.ReferenceEvidence.str.startswith('Provisional')]
    for ax,condition in zip(axes,CONDITIONS):
        sub=ref[ref.Condition.eq(condition)].set_index('Gene').loc[FAL+[THT[0]]]
        delta=sensitivity[(sensitivity.ControlStrategy=='Mk1')&(sensitivity.Metric=='delta')&sensitivity.Condition.eq(condition)&~sensitivity.ReferenceEvidence.str.startswith('Provisional')].set_index('Gene').loc[FAL+[THT[0]]]
        for offset,col,label,c in [(-.27,'PearsonRank','All-sample Pearson','#777777'),(-.09,'ZeroLagRank','Effect-size zero lag','#c17b23'),(.09,'BestLagRank','Effect-size best lag','#356da8')]:
            ax.scatter(np.arange(5)+offset,sub[col],s=35,color=c,label=label)
        ax.scatter(np.arange(5)+.27,delta.ZeroLagRank,s=35,color='#319378',label='Delta zero lag')
        ax.set(xticks=range(5),xticklabels=['240','250','260','270','THT790'],yscale='log',ylim=(.7,1600),title=condition,
            ylabel='Rank among 1,131 metabolite features (lower is better)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8);fig.subplots_adjust(bottom=.2)
    save_fig(fig,'10_reference_association_rank_comparison','The same five covered reference pairs and 1,131 metabolite features are used. All-sample Pearson uses 30 observations across the full design; treatment-specific MATE uses three control-corrected summaries. These answer different questions. Pearson on the same three response summaries is mathematically identical to MATE zero-lag centered cosine. No superiority claim follows from these ranks alone.')

    # 11. Set-level null distributions.
    null=table('23');observed=table('22')
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for row,panel in enumerate(['Falcarindiol','THT retained']):
        for col,metric in enumerate(['MedianPearson','ModuleCoMembershipFraction']):
            ax=axes[row,col]
            for model,c in zip(['random filtered genes','expression/dispersion matched','contiguous retained genes'],['#5283b5','#b78a3b','#6c9b70']):
                sub=null[(null.Panel==panel)&(null.NullModel==model)]
                ax.hist(sub[metric],bins=np.linspace(-.5,1,28) if col==0 else np.linspace(-.02,1.02,25),density=True,histtype='step',lw=1.5,color=c,label=model)
            value=observed[(observed.Panel==panel)&(observed.Metric==metric)].Observed.iat[0]
            ax.axvline(value,color='black',ls='--',label='Reference panel')
            ax.set(title=panel+' | '+metric,xlabel=metric,ylabel='Density')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=8);fig.subplots_adjust(bottom=.16,hspace=.4)
    save_fig(fig,'11_observed_vs_null_gene_set_statistics','Two thousand gene-set permutations per panel and null model preserve dependence among pairs within each set. Matching uses original RPKM mean/dispersion. Contiguous controls are consecutive retained genes, without matching physical span. References were selected for pathway relevance; these tests are exploratory and do not validate new biochemical functions.')

    # A focused diagnostic makes the denominator effect visible rather than hiding it in a heatmap.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,col,title in [(axes[0],'ResponseDeltaZ','Observed mean difference'),(axes[1],'ResponseEffectSize','Standardized effect size')]:
        for g,c in [(THT[0],COLORS['THT/HCAA']),('M316T772','#2a8d75')]:
            sub=trajectories[(trajectories.ControlStrategy=='Mk1')&(trajectories.Feature==g)&trajectories.Condition.eq('Cf')].sort_values('Time')
            ax.plot(TIMES,sub[col],marker='o',label=g,color=c)
        ax.set(xticks=TIMES,title=title,xlabel='Hours',ylabel='Response');ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig,'12_THT_effect_size_denominator_diagnostic','Cf versus Mk1: the same samples give almost identical THT790/M316T772 mean-difference trajectories but opposite standardized-effect shapes. With n=2, low replicate variance can move the apparent effect-size peak. These are different estimands; standardized-effect timing should not be interpreted as abundance timing.')

    # Feature-versus-module fidelity in the complete matched-control rerun.
    fidelity=[]
    for row in membership.itertuples():
        for condition in CONDITIONS:
            feature=trajectories[(trajectories.Feature==row.Feature)&(trajectories.ControlStrategy=='Mk1')&trajectories.Condition.eq(condition)].sort_values('Time').ResponseDeltaZ.values
            module=actual[row.Modality][actual[row.Modality].ID.eq(row.Module)&actual[row.Modality].Condition.eq(condition)][TCOLS].iloc[0].values.astype(float)
            fidelity.append(dict(Feature=row.Feature,Module=row.Module,Condition=condition,Metric='delta',
                PearsonShape=cosine(feature,module),FeaturePeakTime=TIMES[np.argmax(feature)],ModulePeakTime=TIMES[np.argmax(module)],
                Run='Complete Mk1 delta rerun; module fingerprints refitted on 24 samples'))
    save_table('41_complete_rerun_feature_module_fidelity',pd.DataFrame(fidelity))
    fig,axes=plt.subplots(3,3,figsize=(16,11),sharex=True,sharey=True)
    comparisons=[('240-containing modules',['RNA::cluster063_DR_25_63','RNA::cluster215_DR_25_215'],[FAL[0]],['M225T2033']),
                 ('250/260-containing module',['RNA::cluster228_DR_25_228'],FAL[1:3],['M225T2033']),
                 ('270/THT-containing modules',['RNA::cluster008_DR_25_8','RNA::cluster016_DR_25_16'],[FAL[3],THT[0]],['M316T772'])]
    for row,(label,rmodules,genes,metabolites) in enumerate(comparisons):
        metmodules=['MET::cluster015_DR_25_15','MET::cluster024_DR_25_24','MET::cluster043_DR_25_43'] if row<2 else ['MET::cluster011_DR_25_11']
        for j,condition in enumerate(CONDITIONS):
            ax=axes[row,j]
            for module in rmodules+metmodules:
                mod=module.split('::')[0]
                vals=actual[mod][actual[mod].ID.eq(module)&actual[mod].Condition.eq(condition)][TCOLS].iloc[0].values.astype(float)
                ax.plot(TIMES,normalize(vals),marker='s' if mod=='RNA' else 'o',ls='--',lw=1,alpha=.7,
                    color='#444444' if mod=='RNA' else '#2a8d75',label=mid(module))
            for k,feature in enumerate(genes+metabolites):
                vals=trajectories[(trajectories.Feature==feature)&(trajectories.ControlStrategy=='Mk1')&trajectories.Condition.eq(condition)].sort_values('Time').ResponseDeltaZ.values
                ax.plot(TIMES,normalize(vals),marker='.',lw=1.5,color=['#2a6fba','#bd6435','#884a99'][k],label=feature.replace('Solyc',''))
            ax.set(xticks=TIMES,title=condition+' | '+label,ylabel='Centered, unit-norm trajectory',xlabel='Hours')
            ax.legend(fontsize=6,ncol=2)
    fig.tight_layout()
    save_fig(fig,'13_feature_and_module_trajectory_fidelity','Complete Mk1 delta rerun. Solid curves show reference features; dashed curves show refitted module fingerprints. All points are measured-time summaries at 12/24/48 h. Each curve is independently centered and normalized for shape comparison, so magnitude and baseline differences are not represented. Numerical fidelity for every feature/module/treatment is in table 41.')

    tht_summary=[]
    for gene in THT:
        for condition in CONDITIONS:
            sub=trajectories[(trajectories.Feature==gene)&(trajectories.ControlStrategy=='Mk1')&trajectories.Condition.eq(condition)].sort_values('Time')
            candidates=sensitivity[(sensitivity.Gene==gene)&(sensitivity.ControlStrategy=='Mk1')&sensitivity.Condition.eq(condition)&sensitivity.Metric.eq('delta')].sort_values('ZeroLagRank')
            top=candidates.iloc[0]
            tht_summary.append(dict(Gene=gene,Condition=condition,Modules=';'.join(membership[membership.Feature==gene].Module),
                Delta12=sub.ResponseDeltaZ.iloc[0],Delta24=sub.ResponseDeltaZ.iloc[1],Delta48=sub.ResponseDeltaZ.iloc[2],
                MaximumDelta=sub.ResponseDeltaZ.max(),PeakDeltaTime=sub.PeakPositiveDeltaTime.iloc[0],
                EffectSizePattern=sub.EffectSizePattern.iloc[0],TopHCAACandidateWithinPanel=top.Metabolite,
                CandidateZeroLagSimilarity=top.SimilarityLag0,CandidateRankAmongAll1131=top.ZeroLagRank,
                Interpretation='Descriptive candidate ranking; no substrate-specificity inference; weak responses may have unstable peaks'))
    save_table('42_THT_paralog_temporal_summary',pd.DataFrame(tht_summary))

    # Evidence statements and hypothesis verdicts use explicit source tables.
    hypotheses=[
        ('A','Early falcarindiol transcription followed by accumulation','Partially supported','Suggestive',
         'Cf mean-difference peaks: all four genes 12 h; M225T2033 48 h. Bootstrap peak ordering is positive in 81.6–100% of draws, but selected lag signs disagree and are unstable. Ct/Mz do not establish a matched-control induction sequence.','08;15;24','03_observed_reference_trajectories'),
        ('B','Selected HCAA features respond earlier than falcarindiol','Supported descriptively in Cf','Moderately supported',
         'All eight requested HCAA candidates and M316T772 peak at 12 h in Cf mean contrasts; M225T2033 peaks at 48 h. Cross-treatment patterns differ.','08;29','03_observed_reference_trajectories'),
        ('C','PAL-family features can resemble falcarindiol in one treatment','Supported descriptively','Moderately supported',
         'Cf mean-difference Pearson M446T648/M225T2033 = 0.9898; their nine-cell correlation across treatments = −0.2540. Chemical identities remain provisional.','36;17','03_observed_reference_trajectories'),
        ('D','Multiple elicitors add discriminatory information','Supported for a specificity challenge','Moderately supported',
         'The PAL/falcarindiol resemblance in Cf is lost across the nine matched-control response cells. Ordinary multivariate response analysis also captures this; not unique evidence for MATE superiority.','28;36','10_reference_association_rank_comparison'),
        ('E','THT paralogs have distinct regulation and HCAA associations','Regulatory divergence is suggestive; enzyme specificity unresolved','Suggestive',
         'Six retained loci occupy several module groups and show different response trajectories. Rankings depend strongly on effect-size versus mean-difference scoring. No paralog-specific biochemical assignment follows.','05;08;15;24;27','05_THT_HCAA_response_sensitivity')]
    hf=pd.DataFrame(hypotheses,columns=['Hypothesis','Question','Verdict','EvidenceCategory','NumericalEvidence','SourceTables','Figure'])
    save_table('38_biological_hypotheses',hf)
    evidence=[
        ('Corrected unimodal upstream networks were used','Strongly supported','Input hashes and all DR25 member sets match; 385 RNA and 45 MET modules; ranking distinct-partners-v1.','02_input_and_provenance_audit','01_genomic_and_module_organization','sources/upstream_provenance.json','Upstream SQLite provenance'),
        ('All requested metabolites and the four falcarindiol genes entered MATE','Strongly supported','16/16 metabolite references and 4/4 falcarindiol genes retained; all are module-assigned.','04_reference_recovery','02_observed_replicate_heatmap','results/MATE_RNA_modules.csv;results/MATE_MET_modules.csv','User reference panel'),
        ('PAL/4CL gene recovery can be evaluated in the supplied run','Not evaluable with available data','Both genes occur in original RNA but are excluded by the supplied 3,978-gene filter. Their failure to appear is input coverage, not a MATE discovery failure.','04_reference_recovery','02_observed_replicate_heatmap','extra_files/rnaseq.rpkm.csv','MEANtools2025'),
        ('The four falcarindiol genes form one supplied DR25 module','Contradicted','No module contains all four; only 250/260 share module 228.','05_reference_module_membership','01_genomic_and_module_organization','tomato_coex.sqlite','Jeon2020'),
        ('Module organization cleanly separates falcarindiol and THT biology','Contradicted','RNA modules 8 and 16 contain 270, THT790 and THT710; module 39 contains 270 and THT710.','09_module_composition_cohesion','07_prioritized_cross_omics_module_network','tomato_coex.sqlite','Predefined pathway panel; no negative ground truth'),
        ('Falcarindiol-containing module trajectories represent M225T2033 in every treatment','Contradicted','Complete Mk1 delta rerun: feature/module Pearson 0.997–1.000 in Cf, −0.863 to −0.788 in Ct and −0.784 to −0.723 in Mz. Module summarization obscures this member in the latter treatments.','41_complete_rerun_feature_module_fidelity','13_feature_and_module_trajectory_fidelity','validation_2026-11-25/matched_Mk1_delta_run/Mk1_delta_MET_trajectory_descriptors.csv','Observed module/member comparison; no biochemical claim'),
        ('A precise biochemical delay is recovered','Unsupported','Only three measured times; a discrete nonzero shift retains two positions with 12/24 h gaps; all continuous supported lags are absent by design.','13_lag_background_summary','06_zero_lag_and_similarity_gain','results/MATE_cross_omics_lag_all_pairs.csv;results/MATE_continuous_lag_all_pairs.csv','Implemented MATE metrics'),
        ('Absence of supported continuous lags proves synchrony','Unsupported','The run requires four observed positions; none can pass with three. Even a minimum of three would exclude nonzero shifts on these shared time spans.','14_saved_continuous_support_audit','06_zero_lag_and_similarity_gain','results/MATE_continuous_lag_all_pairs.csv','Measured support and source code'),
        ('THT790/M316T772 is associated in Cf mean responses','Moderately supported','All-sample Pearson 0.8869 (rank 2/1131); Cf Mk1 delta similarity ~1.000 (rank 1/1131); effect-size similarity −0.993.','27_response_statistic_sensitivity','12_THT_effect_size_denominator_diagnostic','jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv;jeon2020_fungal_metabolomics_feature_zscaled.csv','MEANtools2025; same dataset'),
        ('THT expression coordination exceeds these null backgrounds','Moderately supported','Median pairwise PCC 0.8346; random, expression-matched and contiguous null tests give BH q 0.0180, 0.0330 and 0.0345. Small, selected family panel.','22_genomic_set_permutation_summary','11_observed_vs_null_gene_set_statistics','extra_files/rnaseq.rpkm.csv','SL2.50 annotation; selected reference family'),
        ('Genomic proximity predicts stronger expression coordination within each panel','Unsupported','Exact label-permutation p=0.2083 for falcarindiol and 0.5278 for THT; low power.','31_spatial_expression_permutations','01_genomic_and_module_organization','sources/Solanum_lycopersicum.SL2.50.40.gff3.gz','Ensembl Plants 40 / ITAG2.4'),
        ('Repeated PAL ions constitute six independent biological recoveries','Unsupported','All six provisional ions are in MET 7; close RT and high abundance correlation indicate redundancy requiring family-level interpretation.','17_ion_family_redundancy','09_module_overlap_redundancy','extra_files/jeon2020_filtered_metabolomics.csv','MEANtools panel; provisional structural interpretation'),
        ('This dataset demonstrates MATE outperforms conventional correlation','Unsupported','No consistent reference-rank improvement in the tested settings; zero-lag centered cosine equals Pearson on the same responses. Only five covered, dependent reference pairs and no validated negatives.','16_retrieval_comparison','10_reference_association_rank_comparison','results/MATE_cross_omics_lag_all_pairs.csv','Same-dataset comparison'),
        ('Specific THT paralogs catalyze specific candidate HCAAs','Not evaluable with available data','Computational association and provisional metabolite identity do not establish enzyme substrate specificity.','15_feature_associations_and_THT_HCAA','05_THT_HCAA_response_sensitivity','extra_files/jeon2020_filtered_metabolomics.csv','Independent biochemistry not supplied')]
    ev=pd.DataFrame(evidence,columns=['Conclusion','EvidenceCategory','NumericalEvidence','NumericalTable','Figure','SourceFileRelativeToData','BiologicalReference'])
    ev=ev.rename(columns={'SourceFileRelativeToData':'SourceFileRelativeToValidation'})
    ev['SourceFileRelativeToValidation']=ev.SourceFileRelativeToValidation.map(lambda text:';'.join(
        s if (out/s).exists() else '../'+s for s in text.split(';')))
    save_table('39_conclusion_evidence',ev)
    limits=[
        ('Controls','Saved run pools Mk1/Mk2; Mk1 is the confirmed matched control','New Mk1 delta run plus isolated-reference sensitivity; original outputs preserved'),
        ('Replicates','RNA and supplied MATE metabolomics each have two treatment replicates; source LC-MS has three','All third replicates inspected and exported; no observations removed as outliers'),
        ('Mock variability','M225T2033 at 48 h in Mk1 has source values 124747.34,14557.64,14912.34','Report replicate values; avoid inferring Mz/Ct induction from an unstable reference mean'),
        ('Timing metric','Effect size includes time-varying replicate variance; peaks differ from mean abundance','Report both estimands, separate classifications and explicit units'),
        ('Sampling','12/24/48 h; interpolation creates no independent observations','Lag interpretation remains exploratory; no reaction-time or causal claim'),
        ('Statistical references','Five covered published pairs are dependent; most are pathway membership, not direct enzyme-product pairs','Report retrieval descriptively; no precision or specificity estimate'),
        ('Network construction','Modules were learned with both mock panels and original sample set','Matched reanalysis holds upstream modules fixed; no matched-only re-clustering claimed'),
        ('Genomics','Heinz SL2.50/ITAG2.4 historical reference; experiment uses VF36; some short gene models','Coordinates are consistent reference coordinates, not validated VF36 physical distances'),
        ('GO and annotations','No tomato GO enrichment supplied; metabolite identities partly provisional','No invented functional enrichment or structural assignment'),
        ('Unperformed robustness','Other decay rates, independent datasets, enzyme-family-matched nulls and full network re-clustering not run','Explicitly not evaluable; selected panel tests are exploratory'),
        ('Exact run provenance','Original full MATE CLI/commit not recorded in outputs','Recoverable settings verified numerically; current code hashes and new rerun command saved'),
        ('Embedding','UMAP proximity changes with seed/neighbors; redundant transition columns add no independent dimension','Use original-space distances; five explicit UMAP configurations plus PCA')]
    save_table('40_limitations_and_scope',pd.DataFrame(limits,columns=['Issue','Finding','Handling']))
    pd.DataFrame(figures).to_csv(out/'figure_index.csv',index=False)

    # Human-readable report and manuscript draft are assembled from audited values.
    build_report(out,tables,figures,ev,hf)
    manifest=json.loads((out/'analysis_manifest.json').read_text())
    manifest['ValidationRenderScriptSHA256']=sha(Path(__file__))
    manifest['FullMatchedDeltaRerunCommand']='sources/run_matched_Mk1_delta.sh'
    manifest['EmbeddingStabilityConfigurations']=[{'seed':s,'neighbors':n,'min_dist':.1} for s,n in configurations]
    manifest['DerivedSourceHashes']={str(p.relative_to(out)):sha(p) for p in (out/'matched_Mk1_delta_run').glob('*.csv')}
    manifest['Outputs']={'NumericalTables':len(tables),'Figures':len(figures),'Report':'report.html','Manuscript':'manuscript_draft.txt'}
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Report:',out/'report.html',flush=True)


def build_report(out,tables,figures,evidence,hypotheses):
    def get(prefix):return next(v for k,v in tables.items() if k.startswith(prefix+'_'))
    def show(df,columns=None):
        return '<div class="table">'+(df[columns] if columns else df).to_html(index=False,float_format=lambda x:f'{x:.4g}',escape=True)+'</div>'
    def fig(number):
        f=next(f for f in figures if f['Name'].startswith(number+'_'))
        return f'<figure><a href="{f["PDF"]}"><img src="{f["PNG"]}" loading="lazy"></a><figcaption>{html.escape(f["Caption"])}</figcaption></figure>'
    linked_evidence=evidence.map(lambda x:html.escape(str(x)))
    linked_evidence['NumericalTable']=evidence.NumericalTable.map(lambda s:f'<a href="tables/{s}.csv">{html.escape(s)}</a>')
    linked_evidence['Figure']=evidence.Figure.map(lambda s:f'<a href="figures/{s}.pdf">{html.escape(s)}</a>')
    linked_evidence['SourceFileRelativeToValidation']=evidence.SourceFileRelativeToValidation.map(lambda s:'; '.join(
        f'<a href="{html.escape(p)}">{html.escape(p)}</a>' for p in s.split(';')))
    evidence_html='<div class="table">'+linked_evidence.to_html(index=False,escape=False)+'</div>'
    audit=get('02');recovery=get('04');composition=get('09');boot=get('24');perm=get('22')
    matched=next(v for k,v in tables.items() if k.startswith('33_'))
    # Exact module-level reference results in the separate production rerun.
    rmods=get('05');thtmods=rmods[rmods.Feature.eq(THT[0])].Module.tolist();metmods=rmods[rmods.Feature.eq('M316T772')].Module.tolist()
    exact=matched[matched.Condition.eq('Cf')&matched.TranscriptModule.isin(thtmods)&matched.MetaboliteModule.isin(metmods)]
    exact_text='; '.join(f'{mid(r.TranscriptModule)}–{mid(r.MetaboliteModule)}: zero-lag {r.Similarity_Lag0:.3f}, rank {int(r.ZeroLagPartnerRank)}/45' for r in exact.itertuples())
    texts={}
    texts['Results']=f"""The supplied fungal-elicitor dataset contained 3,978 transcript features and 1,131 LC-MS features across 30 labeled samples. Input hashes and module member sets matched corrected unimodal mutual-rank networks at decay rate 25, yielding 385 transcriptomic and 45 metabolomic modules. All four falcarindiol genes and all 16 predefined metabolite features were retained. PAL (Solyc10g086180) and 4CL (Solyc03g117870) were present in the original transcriptome but excluded from the filtered MATE input; gene-level PAL pathway recovery could therefore not be assessed.

The four falcarindiol loci were distributed across seven RNA modules, with only Solyc12g100250 and Solyc12g100260 sharing a module (RNA 228). Solyc12g100270 shared RNA modules 8 and 16 with THT-panel genes Solyc08g068790 and Solyc08g068710, demonstrating that upstream expression modules did not exclusively separate these pathways. The six PAL-associated ions occupied one metabolomic module (MET 7), while M225T2033 occurred in MET 15, 24 and 43. These overlapping recoveries were not independent discoveries. In the matched-control delta rerun, the three falcarindiol-containing module trajectories agreed with M225T2033 in Cf (feature/module Pearson 0.997–1.000), but opposed it in Ct (−0.863 to −0.788) and Mz (−0.784 to −0.723). Module membership alone therefore did not establish condition-specific trajectory fidelity.

After identifying that the saved run pooled two mock panels, Mk1 was confirmed as the matched fungal control. In Cf, mean-difference profiles of all four falcarindiol genes peaked at 12 h, whereas M225T2033 peaked at 48 h. This observed ordering was consistent with later accumulation but did not establish a fixed biochemical delay. Selected HCAA features and M316T772 peaked at 12 h under Cf. M446T648 resembled M225T2033 within Cf (response Pearson 0.990), but their correlation across nine treatment–time response cells was −0.254, illustrating the discriminatory value of treatment context.

Association rankings were sensitive to the response statistic. Solyc08g068790 and M316T772 had an all-sample Pearson correlation of 0.887 (rank 2 among 1,131 metabolite features). Their Cf Mk1 mean-difference trajectories were nearly identical (zero-lag rank 1), whereas standardized-effect trajectories were negatively aligned (similarity −0.993). A separate complete MATE run using Mk1 and delta responses gave {exact_text}. The earlier standardized-effect sensitivity retained the original fingerprints and isolated reference choice; the complete rerun refitted fingerprints on the retained 24 samples.

No continuous lag met the supported-lag criteria: the run required four measured time positions, while only three were available. Nonzero discrete shifts used two positions with unequal 12 h and 24 h displacements, summarized by an 18 h median. For Cf falcarindiol pairs, the selected effect-size lag was retained in only 38.4–40.0% of replicate bootstrap draws. Thus strong optimized similarities did not establish stable delays. No consistent retrieval advantage over conventional correlation was demonstrated in this limited reference panel."""
    texts['Discussion']="""The dataset supports descriptive temporal interpretation, including early Cf transcription followed by later falcarindiol-ion accumulation and earlier HCAA-associated responses. Multiple treatments help distinguish otherwise similar response shapes, but this information is also available to conventional analysis of the same response matrix. MATE zero-lag centered cosine is mathematically equivalent to Pearson correlation on the same response values; its contribution here is the organization and visualization of control-corrected trajectories, transitions and module relationships rather than a demonstrated new measure of association.

Two issues constrain pathway recovery. First, independently constructed coexpression modules can mix genes from distinct defense pathways, and module summarization can obscure feature-level differences. The shared 270/THT modules are informative regulatory groupings but cannot be interpreted as pathway-specific units. Global coabundance is also insufficient to guarantee treatment-specific fidelity: the falcarindiol modules follow their reference ion under Cf but oppose it under Ct and Mz. Dominant responses in the pooled network can conceal weaker or different responses under individual treatments. Second, timing of a standardized effect size reflects both the mean response and replicate variance. With two measurements per group, a small variance denominator can produce an apparent late effect-size peak despite an early abundance response. The THT790/M316T772 example demonstrates why effect-size timing and abundance timing require separate interpretation. Delta responses are useful for this descriptive analysis, while neither score estimates biochemical reaction rates.

The THT panel exhibited stronger coexpression than the tested random backgrounds, but its genomic proximity did not imply complete module co-membership or a monotonic distance–coexpression relationship. This is compatible with shared defense regulation combined with regulatory divergence. It does not establish paralog-specific enzyme activities. Provisional metabolite annotations, correlated ions and same-dataset computational references further limit claims of biochemical specificity.

The most defensible contribution is an auditable account of treatment-specific dynamics and sensitivity to control and response definitions. Quantitative lag superiority, new catalytic assignments and general superiority to conventional integration remain unsupported. Independent datasets with denser temporal sampling and experimentally supported gene–metabolite relationships are needed to establish these claims."""
    texts['Validation methods']="""We fixed the reference panel before evaluation and did not use pathway labels to construct modules or embeddings. SQLite databases were opened read-only. Source hashes, corrected mutual-rank provenance, input normalization, DR25 member sets and SVD fingerprints were verified. Original saved scores were reconstructed independently for every module pair. The source mock label “2hpi” was confirmed by the user as a 12 h typo; Mk1 was confirmed as the matched fungal mock. We preserved the saved pooled-reference outputs, performed isolated-reference sensitivity analyses with the saved fingerprints, and ran a complete separate MATE analysis using Mk1 metadata, delta responses and the same upstream modules.

All-sample correlations and cross-omics mutual ranks used identical supplied feature sets and sample identities. Treatment-specific lag and zero-lag ranks used the same metabolite background for each RNA feature or module. Cross-omics MR applied the upstream signed-correlation ordering and absolute-Pearson cutoff 0.2; these are newly computed baselines, not historical published edge weights. Positive lag denotes RNA preceding metabolite values. Discrete scores center full trajectories before alignment; continuous scores recenter shifted overlaps and, for these linear curves, equal Pearson correlation on interpolated aligned values. The latter interpolation does not increase measured support.

We assessed module overlap with Jaccard and overlap coefficients; source exact m/z, retention times and abundance correlations characterized provisional ion families. Genomic coordinates used one archived annotation, Ensembl Plants release 40 SL2.50 with ITAG2.4 models. Whole-gene-set permutations (2,000 per panel/null, seed 20261125) compared median expression correlation and module co-membership against uniform filtered genes, expression/dispersion-matched genes and consecutive retained genomic genes. Benjamini–Hochberg correction covered the 12 reported set-level tests. Exact within-panel gene-label permutations assessed distance versus coexpression. Replicate bootstrap (500 draws per condition) resampled treatment and Mk1 groups independently between omics, preserving within-layer feature dependence. These sparse resamples were treated as diagnostics; zero-variance fallbacks were tracked. Reference-retrieval nulls randomized metabolite identity in rankings obtained by repeating the full lag search, preserving shared metabolite references across genes.

Joint PCA and UMAP used measured delta responses and their two transitions after column standardization. UMAP seeds 42, 7 and 101 at 15 neighbors and seed 42 at 5 and 30 neighbors assessed display sensitivity. Original five-column trajectory distances and same-condition cross-omics neighbor ranks were retained. No UMAP position was used as proof of biological association."""
    texts['Limitations']="""Three unequal time points cannot identify precise delays. A nonzero discrete shift pairs 12→24 h and 24→48 h and leaves two measured positions; a continuous shift uses interpolated support derived from the same sparse observations. Best-lag selection inflates similarity and does not establish significance or causality. The standardized-effect score is sensitive to replicate variance and falls back to raw differences when pooled variance is zero, which frequently occurs in two-replicate bootstraps. Mk1 controls contain a highly variable 48 h M225T2033 measurement (124,747 versus 14,558 and 14,912 source intensity units); no outlier was removed. Only two of the three available LC-MS replicates entered the saved run. Module overlap, redundant ions, filtered-out PAL/4CL genes, provisional metabolite identities and shared biological regulation limit specificity. The selected five covered reference pairs are dependent and include published computations on the same dataset; no validated negative set exists. Heinz reference coordinates are not a validation of VF36 genome structure, and some historical gene models are short. Alternative decay rates, a complete re-clustering under matched-only samples, independent test datasets and comparator enzyme-family panels were not evaluated. Original full MATE run provenance was unavailable beyond recoverable output settings and current source hashes."""
    texts['Novelty and figure proposal']="""No new enzyme–product reaction or precise biochemical delay is established. Manuscript candidates are the measured Cf ordering, treatment-context specificity challenge, mixed falcarindiol/THT module organization and response-statistic sensitivity. These are biological/regulatory hypotheses and methodological findings requiring further validation. A main figure could combine observed trajectories (Figure 3), the THT denominator diagnostic (Figure 12), genomic/module organization (Figure 1) and reference-rank comparison (Figure 10). Other figures are suitable as supplementary analyses. Do not claim that MATE recovered novel substrate specificity or generally outperformed correlation from this dataset."""
    manuscript='TOMATO MATE VALIDATION — DRAFT FOR SCIENTIFIC REVIEW\n2026-11-25\n\n'+ '\n\n'.join(k.upper()+'\n'+v for k,v in texts.items())
    (out/'manuscript_draft.txt').write_text(manuscript+'\n')
    intro="""<p><strong>The supplied run supports a descriptive pathway-timing case study, but does not establish reliable biochemical lag estimates or superiority over conventional correlation.</strong> Control selection and the response statistic materially affect the conclusions. The original results are preserved; the separate matched-Mk1 delta run is an explicitly labeled reanalysis.</p>
    <p>Scope: fungal elicitors Cf and Mz plus chitin (Ct); 12, 24 and 48 h; DR25 only. The original study experimentally implicated the chromosome-12 cluster in falcarindiol biology; the PAL/THT associations are computational references from a later analysis of the same underlying dataset. These reference types carry different evidential weight. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6956849/">Jeon et al., Cell (2020)</a>; <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12327601/">MEANtools, PLOS Biology (2025)</a>.</p>"""
    body=['<h1>Tomato MATE biological and methodological validation</h1><p class="date">25 November 2026 · independent critical evaluation · observed data separated from interpolation</p>',intro,
          '<h2>Data integrity and design</h2>',show(audit,['Modality','InputFeatures','NetworkNodes','Modules','Samples','Normalization','MaxFingerprintReconstructionError']),
          '<p>The current checkout identifies itself as MATE 0.1. The original full command and commit were not recorded. Recoverable settings are: reference-aware effect-size trajectories, pooled MK, linear continuous curves, 3 h grid, lags −12…+12 h in 3 h increments, overlap minimum 0.70, gain minimum 0.05, observed support minimum 4 and no overlap penalty. The saved classifications exactly reproduce the default transition threshold 0.5; this is numerical consistency rather than an original command record. All saved scores were independently reconstructed; see numerical table 32. User confirmations resolve the mock source typo and identify Mk1 as the matched fungal control.</p>',
          '<p>RNA values reproduce feature-wise z-scoring of supplied RPKM without log transformation; LC-MS values reproduce feature-wise z-scoring of supplied intensities. Upstream filtering removed one additional RNA feature with an exact zero after standardization (table 30). Both mock panels participated in upstream network generation; the matched rerun changes downstream sample/reference use while holding these modules fixed.</p>',
          '<h2>Reference coverage and module organization</h2>',show(recovery,['Feature','PresentInOriginal','PresentInFilteredInput','ModuleMembership','ReasonForExclusion']),fig('01'),fig('02'),
          '<h2>Observed treatment responses and formal transitions</h2>','<p>Figure 3 shows measured mean contrasts with replicate uncertainty and actual unequal time intervals. Figure 4 shows formal transitions in standardized effect size. The estimands differ; an effect-size peak is not an abundance peak. Saved MATE AUC uses unit-spaced time steps; validation tables also provide hour-weighted AUC and do not substitute one for the other.</p>',fig('03'),fig('04'),
          '<h2>Pathway recovery, THT associations and control sensitivity</h2>',fig('05'),fig('12'),
          '<p>In the complete matched-reference delta rerun: '+html.escape(exact_text)+'. The feature-level THT790/M316T772 relationship is already strong under conventional correlation. Module-level recovery should be reported separately because the metabolomic module contains other ions and the RNA modules contain mixed pathway references.</p>',
          '<p>All six retained THT-panel genes show their largest Cf mean contrast at 12 h. Under Mz, Solyc08g068730 decreases from 1.333 to 0.180 feature-z contrast units between 12 and 48 h; Solyc08g068780 has a weaker response and its largest contrast is 0.404 at 48 h. This supports descriptive regulatory heterogeneity, with amplitudes and uncertainty retained in the tables. Candidate HCAA rankings and exact module memberships for each paralog are in table 42; they are not enzyme–product assignments.</p>',
          '<h2>Lag evidence and background behavior</h2>','<p>Positive lag means RNA(t) is compared with metabolite(t+lag). A discrete +1 step spans 12 h for the first alignment and 24 h for the second; its reported 18 h median is not a constant fitted delay. Discrete MATE scores are cropped full-profile-normalized cosines, so a two-position score is not automatically ±1. Continuous scores recenter their aligned overlap, making them equivalent to Pearson correlation on the aligned interpolated values in this implementation.</p>',
          show(get('13'),['ControlStrategy','Condition','DiscreteNonzeroFraction','DiscreteNearPerfectFraction','ContinuousNonzeroFraction','ContinuousNearPerfectFraction','SupportedContinuousPairs']),
          '<p>These near-perfect background scores are not a calibrated false-positive rate: background pairs can contain genuine defense regulation. They demonstrate low selectivity of high optimized similarity alone. Three measured time points cannot satisfy the configured support minimum of four; all nonzero shifts retain at most two measured positions per layer. Thus an empty supported file does not prove synchrony. Continuous raw optima, bootstrap stability and observed ordering must remain separate.</p>',fig('06'),
          '<h2>Reference associations versus conventional correlation</h2>',fig('10'),
          '<p>Zero-lag MATE centered cosine is exactly Pearson correlation when applied to the same three response values. Apparent gains or losses relative to all-sample Pearson can originate from control correction, variance standardization, module aggregation or loss of observations. The five covered reference pairs include four genes sharing one falcarindiol ion, so their retrieval rates are not five independent validations. Missing PAL genes are excluded from method-failure claims and explicitly counted as coverage limitations. Precision is not estimated because valid negative labels are unavailable.</p>',
          '<h2>Overlapping modules, ion families and joint embeddings</h2>',fig('07'),fig('08'),fig('09'),fig('13'),
          '<p>The six PAL-associated ions occur together in MET 7; exact m/z, retention-time differences and pairwise correlations are in table 17. M284T1010/M285T1011 and the co-eluting ions are handled as provisional families, without assigning structures from mass or coelution alone. Module-level redundancy and inherited pathway mixing restrict interpretation of embedding separation. Seed/neighborhood sensitivity and original-space ranks are in tables 34–35 and 43. For Cf, RNA 8–MET 11 is fourth in original-space distance, second in PCA distance, and ranges from third to eleventh in UMAP distance among same-condition metabolite modules across the five settings. A nearest neighbor in UMAP is a display property, not a biochemical assertion.</p>',
          '<p>Table 41 and Figure 13 show a specific summarization limitation: falcarindiol-containing metabolite modules reproduce M225T2033 closely in Cf (correlations 0.997–1.000), but oppose its measured mean-response shape in Ct (−0.863 to −0.788) and Mz (−0.784 to −0.723). Module trajectories in those treatments must not be described as falcarindiol accumulation trajectories. Sparse sampling and the variable mock measurement also limit how confidently the individual feature can be interpreted.</p>',
          '<h2>Genomic organization and statistical assessment</h2>',show(perm,['Panel','NullModel','Metric','Observed','NullMedian','EmpiricalP','BH_Q']),fig('11'),
          '<p>Coordinates are from a single archived <a href="https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-40/gff3/solanum_lycopersicum/Solanum_lycopersicum.SL2.50.40.gff3.gz">Ensembl Plants 40 SL2.50 annotation</a> whose gene logic identifies ITAG2.4 models. They describe Heinz, not verified experimental VF36 structure. The four falcarindiol loci span 19,024 bp in that annotation; the eight main THT-panel loci span 85,027 bp. Solyc08g006730 is a separate annotated locus near 1.29 Mb; its membership in the biochemical THT family was not established by this analysis. Gene order and gap tables retain exact source IDs.</p>',
          '<p>THT coexpression is elevated relative to the tested backgrounds, but most THT pairs do not share a module. Within-panel distance/coexpression tests are nonsignificant (falcarindiol p=0.2083; THT p=0.5278). The nulls preserve dependence between gene pairs. They are conditional on selected gene panels and available filtered genes, with no matching to complete physical spans or other enzyme families.</p>',
          '<h2>Predefined hypotheses</h2>',show(hypotheses,['Hypothesis','Question','Verdict','EvidenceCategory','NumericalEvidence']),
          '<h2>Conclusions linked to evidence</h2>',evidence_html,
          '<h2>Limitations and incomplete analyses</h2>',show(get('40'))]
    for title,text in texts.items():
        body+=['<h2>'+html.escape(title)+'</h2>']+['<p>'+html.escape(p)+'</p>' for p in text.split('\n\n')]
    links=[]
    for name,df in sorted(tables.items()):links.append(f'<li><a href="tables/{name}.csv">{html.escape(name)}</a> — {len(df):,} rows</li>')
    body+=['<h2>Machine-readable outputs and reproduction</h2><p><a href="analysis_manifest.json">Manifest and hashes</a> · <a href="manuscript_draft.txt">Manuscript draft</a> · <a href="figure_index.csv">Figure index</a> · <a href="sources/run_matched_Mk1_delta.sh">Complete matched-control rerun command</a></p><ul>'+''.join(links)+'</ul>',
        '<p>Reproduce the numerical audit with <code>python3 scripts/validate_tomato_results.py</code>, run <code>bash data_tomato/validation_2026-11-25/sources/run_matched_Mk1_delta.sh</code>, then render with <code>python3 scripts/render_tomato_validation.py</code>. The archived genome annotation and user-provided guidelines are in <code>sources/</code>. Original MATE files and SQLite databases were read without alteration.</p>']
    style='body{font-family:system-ui,sans-serif;max-width:1160px;margin:40px auto;padding:0 25px;line-height:1.65;color:#1c2b38}h1{line-height:1.2}h2{margin-top:2.6em;border-top:1px solid #d9e1e7;padding-top:1em}p{max-width:1000px}.date,figcaption{color:#526575}a{color:#216795}figure{margin:35px 0}img{max-width:100%;height:auto}figcaption{font-size:.9em}.table{overflow:auto;margin:20px 0}table{border-collapse:collapse;font-size:.82em;width:100%}th,td{text-align:left;vertical-align:top;padding:9px;border-bottom:1px solid #e1e7ec}th{background:#eef3f6}code{background:#eef3f6;padding:2px 4px}li{margin:6px 0}@media print{body{margin:0}figure{break-inside:avoid}.table{overflow:visible}h2{break-after:avoid}}'
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tomato MATE validation</title><style>'+style+'</style><body>'+''.join(body)+'</body></html>'
    (out/'report.html').write_text(page)


if __name__=='__main__':main()
