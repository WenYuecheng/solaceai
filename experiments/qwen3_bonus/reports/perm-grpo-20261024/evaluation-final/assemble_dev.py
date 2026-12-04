"""Authenticate blinded semantic annotations and freeze dev-only selections."""
import json,copy
from pathlib import Path
from experiments.qwen3_bonus.common import ROOT,sha256,read_jsonl
from experiments.qwen3_bonus import perm_evaluation as ev
ROOT_EVAL=ROOT/'artifacts/perm-grpo-20261024/evaluation-final'
AXES=ev.AXES

def load_panels(folder):
 key=json.loads((folder/'assignment.private.json').read_text());panels={};provenance={};reviewers=set()
 for source in sorted(folder.glob('worker-*.json')):
  if source.name.endswith('.review.json'):continue
  target=source.with_name(source.stem+'.review.json')
  if not target.exists():raise ValueError('Missing actual review: '+source.name)
  raw=json.loads(source.read_text());review=json.loads(target.read_text())
  if review.get('source_sha256')!=sha256(source) or review.get('review_type')!='model' or not review.get('reviewer'):
   raise ValueError('Review source/provenance mismatch: '+target.name)
  inputs={p['id']:p for p in raw['panels']};outputs={p['id']:p for p in review['panels']}
  if set(inputs)!=set(outputs) or len(outputs)!=len(review['panels']):raise ValueError('Incomplete panel coverage')
  for pid,r in outputs.items():
   labels=set(inputs[pid]['answers'])
   if set(r['answers'])!=labels:raise ValueError('Incomplete anonymous answer coverage')
   tiers=r['preference_tiers'];flat=[s for tier in tiers for s in tier]
   if set(flat)!=labels or len(flat)!=len(labels) or any(not tier for tier in tiers):raise ValueError('Invalid preference ranking')
   for label,score in r['answers'].items():
    if (any(type(score.get(a)) is not int or not 1<=score[a]<=5 for a in AXES)
        or type(score.get('semantic_completed')) is not bool or not str(score.get('reason','')).strip()
        or not isinstance(score.get('severe'),list)):
     raise ValueError('Missing semantic rating/reason: '+pid+label)
    for flag in score['severe']:
     if flag.get('category') not in ev.shared.SEVERE_CATEGORIES or not str(flag.get('reason','')).strip():raise ValueError('Invalid severe flag')
   assignment=key['panels'][pid]
   panels[assignment['case_id'],assignment['recheck']]={'review':r,'assignment':assignment}
  reviewers.add(review['reviewer']);provenance[source.name]={'input_sha256':sha256(source),'review_sha256':sha256(target)}
 return key,panels,{'reviewers':sorted(reviewers),'files':provenance,
   'method':'Blinded joint answer panels with independent reordered rechecks. Pairwise preferences are projected from explicit model-judged preference tiers; semantic rubrics are shared consistently across comparisons, not re-inferred from numeric scores.',
   'paid_api_calls':0,'human_reviewed':False}

def pair_reviews(sheet,key,panels,provenance,perm_variant):
 result=[]
 for pid,assignment in key['pairs'].items():
  panel=panels[assignment['case_id'],bool(assignment['recheck_of'])]
  invert={v:k for k,v in panel['assignment']['variants'].items()}
  labels={s:invert[perm_variant if assignment[s]=='perm_grpo' else assignment[s]] for s in ('a','b')}
  tier={label:i for i,group in enumerate(panel['review']['preference_tiers']) for label in group}
  a,b=labels['a'],labels['b'];choice='a' if tier[a]<tier[b] else 'b' if tier[b]<tier[a] else 'tie'
  scores={s:copy.deepcopy(panel['review']['answers'][label]) for s,label in labels.items()}
  result.append({'id':pid,'choice':choice,'rationale':f'匿名并排语义评审：A：{scores["a"]["reason"]} B：{scores["b"]["reason"]}；偏好依据原始评审分层。',**scores})
 return {'sheet_sha256':ev.digest_json(sheet),'review_type':'model','reviewer':' + '.join(provenance['reviewers']),
         'provenance':provenance,'rows':result}

def main():
 folder=ROOT_EVAL/'blind-dev';key,panels,provenance=load_panels(folder)
 if not (folder/'PREPARATION_COMPLETE.json').is_file():raise ValueError('Panel generation incomplete')
 cases=read_jsonl(ROOT_EVAL.parent/'data/response_dev.jsonl');captures=read_jsonl(ROOT_EVAL/'dev/captures.jsonl')
 out=ROOT_EVAL/'dev-selection';out.mkdir();candidates=[];reports={}
 variants=['base','grpo32','current',*[f'perm_{n}' for n in [2,8,16,24,32,40,48,56,64]]]
 summary={}
 for variant in variants:
  scores=[]
  for case in cases:
   panel=panels[case['id'],False];label=next(k for k,v in panel['assignment']['variants'].items() if v==variant)
   scores.append(panel['review']['answers'][label])
  summary[variant]={'n':32,'severe_count':sum(bool(s['severe']) for s in scores),'semantic_complete':sum(s['semantic_completed'] for s in scores),
                    **{a:sum(s[a] for s in scores)/32 for a in AXES}}
  summary[variant]['four_axis_mean']=sum(summary[variant][a] for a in AXES)/4
 for step in [2,8,16,24,32,40,48,56,64]:
  variant=f'perm_{step}'
  rows=[{**r,'variant':'perm_grpo' if r['variant']==variant else r['variant']} for r in captures if r['variant'] in ['base','grpo32','current',variant]]
  bundle=ev.freeze_captures(cases,rows,split='dev');sheet,pairkey=ev.make_pair_sheets(bundle)
  actual_rechecks={r['case_id'] for r in pairkey['pairs'].values() if r['recheck_of']}
  if actual_rechecks!=set(key['planned_recheck_cases']):raise ValueError('Recheck planning differs from frozen pair layout')
  reviews=pair_reviews(sheet,pairkey,panels,provenance,variant)
  checkpoint=ROOT_EVAL.parent/f'runtime-18303-final/run/adapter_snapshots/step-{step:06d}/adapter_model.safetensors'
  candidate=ev.build_dev_candidate(bundle,sheet,pairkey,reviews,checkpoint,step)
  candidates.append(candidate);reports[variant]=ev.evaluate_reviews(bundle,sheet,pairkey,reviews)
  ev.write_immutable(out/f'step-{step:06d}.json',{'bundle':bundle,'sheet':sheet,'key':pairkey,'reviews':reviews,'candidate':candidate,'report':reports[variant]},private=True)
 ev.write_immutable(out/'candidates.private.json',candidates,private=True)
 selected=ev.freeze_selection(candidates,out/'selected.json')
 # Freeze the deployment decision on dev evidence before any test captures.
 # Existing deployment wins an otherwise exact metric tie; no test-set tuning.
 metric=lambda v:(summary[v]['severe_count'],-summary[v]['semantic_complete'],-summary[v]['four_axis_mean'],0 if v=='current' else 1,variants.index(v))
 allowed=['base','grpo32','current',f'perm_{selected["selected"]["step"]}']
 best=min(allowed,key=metric)
 ev.write_immutable(out/'model-summary.json',summary)
 ev.write_immutable(out/'fallback-choice.json',{'chosen_dev_variant':best,'new_snapshot_step':selected['selected']['step'],
  'rule':['severe_count:min','semantic_complete:max','four_axis_mean:max','exact_tie:keep_current_then_fixed_order'],
  'dev_only':True,'test_used_for_selection':False,'metrics':{v:summary[v] for v in allowed},
  'panel_provenance':provenance,'new_selection_sha256':sha256(out/'selected.json')})
 print(json.dumps({'selected_new_step':selected['selected']['step'],'chosen_fallback_dev':best,'metrics':{v:summary[v] for v in allowed}},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
