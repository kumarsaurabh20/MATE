#!/usr/bin/env python3
"""Snapshot and audit historical lag implementations before changing the scorer."""
import argparse
import ast
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = ['_normalize_profile_for_lag', '_aligned_indices', '_lag_similarity',
             '_lag_time_value', '_continuous_shift_similarity',
             'cross_omics_lag_analysis', 'continuous_cross_omics_lag_analysis',
             'calculate_sigma', 'calculate_trajectory_descriptors']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir',type=Path,default=ROOT.parent/'mate_archive')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'data_tomato/lag_audit_2026-11-25')
    args=parser.parse_args();out=args.output_dir
    (out/'sources').mkdir(parents=True,exist_ok=True)
    before=out/'sources/pre_change_mate'
    if before.exists():raise SystemExit('Pre-change audit already exists; use a new output directory to avoid replacing history.')
    before.mkdir()
    for f in (ROOT/'mate').glob('*.py'):shutil.copy2(f,before/f.name)
    (out/'sources/pre_change_working_tree.patch').write_bytes(subprocess.check_output(['git','diff'],cwd=ROOT))
    sources=[]
    files=['MATE_v2.py','MATE_v2_1_treatment_aware.py','MATE_v2_1_treatment_aware_fixed.py',
           'MATE_v2_2_reference_aware.py','MATE_v2_3.py']
    for name in files:
        p=args.archive_dir/name
        if not p.is_file():raise SystemExit('Required archive missing: '+str(p))
        shutil.copy2(p,out/'sources'/name)
        sources.append((name,'External archive; commit unavailable',p.read_text()))
    for rev,path,name in [('4f7fd82','MATE_v2_4.py','initial_committed_monolith'),
                          ('53187bd','mate/lag.py','refactor_lag'),('aa4d0c0','mate/lag.py','release_lag')]:
        code=subprocess.check_output(['git','show',f'{rev}:{path}'],cwd=ROOT,text=True)
        (out/'sources'/f'{name}_{rev}.py').write_text(code)
        sources.append((name,rev+':'+path,code))
    sources.append(('pre_change_current','Working tree before this audit',(before/'lag.py').read_text()))
    rows=[];signatures=[]
    for name,revision,code in sources:
        tree=ast.parse(code);functions={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
        for fname in FUNCTIONS:
            if fname not in functions:continue
            f=functions[fname];body=f.body[1:] if ast.get_docstring(f) else f.body
            bodyhash=digest(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False).encode())
            signatures.append(dict(Source=name,Revision=revision,Function=fname,Line=f.lineno,
                                   BodySHA256=bodyhash,SourceSHA256=digest(code.encode())))
        code_cross=ast.get_source_segment(code,functions['cross_omics_lag_analysis'])
        rows.append(dict(Source=name,Revision=revision,SourceSHA256=digest(code.encode()),
            ComparisonUnit='Pooled module trajectory' if name=='MATE_v2.py' else 'Module × condition trajectory',
            ModulePairs='Every RNA module × every MET module in the analysis unit',
            TimepointPairs='Common shifts retaining >=2 positions; not arbitrary scalar timepoint pairs',
            SynchronousFirst=False,Search='All configured lags; highest cosine then RMSE',
            DirectionDefault='both',Sign='Positive RNA leads; negative MET leads',
            DiscreteScoring='Center/L2-normalize full profiles, crop, then cosine',
            Interpolation='_continuous_shift_similarity' in functions,
            ContinuousScoring='Center/L2-normalize aligned overlap; cosine equals overlap Pearson' if '_continuous_shift_similarity' in functions else 'Absent',
            WithinTreatments='Condition' in code_cross))
    frame=pd.DataFrame(rows);frame.to_csv(out/'history_comparison.csv',index=False)
    sig=pd.DataFrame(signatures);sig.to_csv(out/'function_hashes.csv',index=False)
    for f in ['_normalize_profile_for_lag','_aligned_indices','_lag_similarity']:
        assert sig[sig.Function.eq(f)].BodySHA256.nunique()==1, 'Historical scoring differs; revise audit before editing'
    notes="""HISTORICAL AUDIT, COMPLETED BEFORE CORE SCORING EDITS — 2026-11-25

Available archive files cover v2.0, v2.1.1, v2.2.1 and v2.3. These files are
outside the Git repository, so their original commits cannot be assigned.
Their source hashes, function hashes, line numbers and snapshots are retained.
Git starts at 4f7fd82 (monolithic source); 53187bd moves code into mate/;
aa4d0c0 brands the public release 0.1. The core discrete scorer is identical
in the archives, initial Git source, refactor and pre-change working tree.

No inspected v2.x implementation performs synchronous-first threshold gating.
All-vs-all means RNA-module × MET-module profiles, not all arbitrary pairs of
individual scalar measurements. v2.0 pools conditions; v2.1 adds module ×
condition states. v2.2 introduces matched-reference response trajectories and
orients SVD toward the module mean. v2.3 adds continuous reconstruction. It
does not reverse the lag sign. Historical negative lag means MET precedes RNA.

The whole-profile-centering/cropping weakness is inherited, not a refactor
regression. The continuous scorer already centers the aligned overlap, unlike
the discrete scorer. The present historical code permits two-position discrete
matches and evaluates both directions by default.

Recent uncommitted changes added overlap/support diagnostics, output controls,
mean-response defaults and metric labels. They did not change the core scoring
function bodies. Their rationale is documented in this conversation and local
documentation, not in an attributable Git commit. Mean responses remain the
default; historical effect-size results require an explicit metric selection.
"""
    (out/'history_findings.txt').write_text(notes)
    proposal="""MINIMAL CORRECTION PROPOSED AFTER HISTORICAL AUDIT

1. Keep SVD fingerprints and the existing module × condition architecture.
2. Default to synchronous-first selection at configurable positive similarity
   threshold 0.8. Preserve exhaustive lag search as an explicit option.
3. Default to RNA-leading candidates. Keep explicit bidirectional mode.
4. Align finite observed values before centering and L2 normalization, matching
   the existing continuous scorer's convention. Require >=3 aligned values for
   scoring, so a two-position shift cannot become a trivially perfect Pearson
   association. Return missing lag evidence with an explicit status, not a
   fabricated scalar correlation. Retain historical scores only in audit files.
5. Keep continuous interpolation and its existing shape metric. Compare curves
   in actual time units; separate model-derived alignment from measured support.
   Keep raw candidates available even if the support shortlist is empty.
6. Report lag-zero baseline, selected lag, gain, overlap/support, search policy
   and status. Distinguish weak/no positive association from synchronous evidence.
7. Do not add arbitrary scalar correlations, rate metrics, accumulation models,
   new fingerprints, member filtering or supervised pathway constraints.

For 12/24/48 h, a +1 index shift has gaps 12 and 24 h, median 18 h; a +2 shift
leaves one observed pair and cannot be scored as a trajectory correlation.
Three observations leave only two positions after a nonzero measured shift;
continuous interpolation can propose model-derived candidates but cannot make
these independent measurements. At uniform displacement 36 h, the two 12–48 h
domains meet at a single endpoint: no overlapping curve segment is available.
With 70% required duration, support is limited to |lag|<=10.8 h on this domain;
the raw search is separate. Compare configured lag bounds 12,24,36 h explicitly.

An early decreasing RNA profile and a later increasing metabolite profile can
show plausible biological ordering without positive shifted shape similarity.
Do not force this example into a positive association: a production–accumulation
model would be a different future method, expressly outside this task.
"""
    (out/'minimal_correction.txt').write_text(proposal)
    maths="""Historical discrete score: z(x)=(x-mean(x))/||x-mean(x)|| over the full profile.
At lag k, take paired indices I_k,J_k and compute cosine(z(x)[I_k],z(y)[J_k]).
Zero lag equals Pearson for finite nonconstant values. Cropped nonzero lags
are generally not Pearson because cropped vectors are not recentered.

Existing continuous score: compare a=x(t), b=y(t+tau) on the overlapping domain,
center each aligned vector, L2-normalize, then take their cosine. This equals
Pearson on aligned interpolated values when both have nonzero variance.

Proposed discrete correction uses the same aligned-window centered cosine,
requiring >=3 finite aligned observations. No new similarity measure is added.

BestLagSimilarity is the selected similarity. BestLagSteps is the measured
index displacement; BestLagTimeMedian is median(t_MET[J]-t_RNA[I]), with all
differences retained. SimilarityGain = selected score - full-window lag-zero
score. Synchronous-first selects zero if the positive baseline meets the
threshold; exhaustive selection maximizes over every configured valid shift.
Gain is a descriptive optimization gain, not a significance test.
"""
    (out/'mathematical_scoring.txt').write_text(maths)
    page='<html><meta charset="utf-8"><title>MATE historical lag audit</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px;line-height:1.6}pre{white-space:pre-wrap}table{font-size:12px;border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}.table{overflow:auto}</style><h1>Historical lag audit and minimal correction</h1>'
    for title,text in [('Findings',notes),('Mathematics',maths),('Proposed correction',proposal)]:
        page+='<h2>'+title+'</h2><pre>'+html.escape(text)+'</pre>'
    page+='<h2>Source comparison</h2><div class="table">'+frame.to_html(index=False)+'</div><p>See history_comparison.csv, function_hashes.csv and sources/ for auditable snapshots.</p></html>'
    (out/'historical_audit.html').write_text(page)
    manifest=dict(Date='2026-11-25',AuditCompletedBeforeScoringChanges=True,
        GitLog=subprocess.check_output(['git','log','--all','--format=%H %ad %s','--date=iso'],cwd=ROOT,text=True),
        SourceHashes={str(p.relative_to(out)):digest(p.read_bytes()) for p in (out/'sources').rglob('*') if p.is_file()})
    (out/'audit_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Historical audit complete:',out/'historical_audit.html')
    print('All archived/current discrete scorer bodies match exactly.')


if __name__=='__main__':main()
