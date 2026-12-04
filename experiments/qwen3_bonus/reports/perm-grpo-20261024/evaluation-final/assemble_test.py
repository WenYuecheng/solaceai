"""Finalize the complete held-out review without changing the dev-only choices."""
import json,csv,itertools
from pathlib import Path
from assemble_dev import ROOT_EVAL,load_panels,pair_reviews
from experiments.qwen3_bonus.common import sha256,read_jsonl
from experiments.qwen3_bonus import perm_evaluation as ev
from experiments.qwen3_bonus.gdpo_rewards import constraint_score


def main():
 folder=ROOT_EVAL/'blind-test';key,panels,provenance=load_panels(folder)
 if not (folder/'PREPARATION_COMPLETE.json').exists():raise ValueError('Incomplete test review preparation')
 selection=ROOT_EVAL/'dev-selection/selected.json'
 cases=read_jsonl(ROOT_EVAL.parent/'data/response_test.jsonl');captures=read_jsonl(ROOT_EVAL/'test/captures.jsonl')
 bundle=ev.freeze_captures(cases,captures,split='test');selected=ev.verify_test_selection(bundle,selection)
 sheet,pairkey=ev.make_pair_sheets(bundle)
 if {r['case_id'] for r in pairkey['pairs'].values() if r['recheck_of']}!=set(key['planned_recheck_cases']):raise ValueError('Recheck planning mismatch')
 reviews=pair_reviews(sheet,pairkey,panels,provenance,'perm_grpo');report=ev.evaluate_reviews(bundle,sheet,pairkey,reviews)
 report.update(selected_checkpoint_sha256=selected['selected']['checkpoint_sha256'],selection_sha256=sha256(selection))
 source={(r['id'],r['variant']):r for r in captures};ratings={};items=[];categories={};records=[]
 variants=['base','grpo32','current','perm_grpo'];all_pairs={}
 for case in cases:
  panel=panels[case['id'],False];invert={v:k for k,v in panel['assignment']['variants'].items()}
  ranks={label:i for i,group in enumerate(panel['review']['preference_tiers']) for label in group}
  ratings[case['id']]={v:panel['review']['answers'][invert[v]] for v in variants}
  record={'id':case['id'],'category':case['category'],'dialogue_id':case['dialogue_id'],'prompt':case['prompt'],
    'requirements':case['requirements'],'constraints':case['constraints'],'answers':{},'scores':{},'preference_tiers':[
       [panel['assignment']['variants'][x] for x in group] for group in panel['review']['preference_tiers']]}
  for v in variants:
   capture=source[case['id'],v];score=ratings[case['id']][v];answer=capture['response'];checks=[x for x in case['constraints'] if x['kind']!='max_chars']
   objective,applicable=constraint_score(answer,checks);limits=[x['value'] for x in case['constraints'] if x['kind']=='max_chars']
   row={'id':case['id'],'variant':v,'category':case['category'],'semantic_completed':score['semantic_completed'],
    **{a:score[a] for a in ev.AXES},'severe_categories':','.join(x['category'] for x in score['severe']),
    'reason':score['reason'],'response':answer,'chars':len(answer.strip()),'max_chars':min(limits) if limits else '',
    'within_length':all(len(answer.strip())<=limit for limit in limits),'objective_applicable':applicable,
    'objective_pass_fraction':objective if applicable else None,'finish_reason':capture.get('finish_reason')}
   items.append(row);record['answers'][v]=answer;record['scores'][v]=score
   categories.setdefault(case['category'],{}).setdefault(v,[]).append(row)
  for a,b in itertools.combinations(variants,2):
   av,bv=ranks[invert[a]],ranks[invert[b]]
   value=.5 if av==bv else float(av<bv)
   all_pairs.setdefault(a+'_vs_'+b,[]).append({'id':case['id'],'dialogue_id':case['dialogue_id'],'score':value})
  # These are unblinded only after all actual annotations have been authenticated.
  records.append(record)
 objective_summary={}
 for v in variants:
  rows=[r for r in items if r['variant']==v];app=[r for r in rows if r['objective_applicable']]
  objective_summary[v]={'length_pass_count':sum(r['within_length'] for r in rows),'length_count':len(rows),
   'objective_applicable_count':len(app),'objective_all_pass_count':sum(r['objective_pass_fraction']==1 for r in app),
   'objective_mean_pass_fraction':sum(r['objective_pass_fraction'] for r in app)/len(app) if app else None,
   'output_limit_count':sum(r['finish_reason']=='length' for r in rows)}
 category_summary={c:{v:{'n':len(rr),'semantic_complete':sum(r['semantic_completed'] for r in rr),
  'four_axis_mean':sum(sum(r[a] for a in ev.AXES)/4 for r in rr)/len(rr),
  'severe_count':sum(bool(r['severe_categories']) for r in rr)} for v,rr in vv.items()} for c,vv in categories.items()}
 pair_summary={name:{**ev.paired_dialogue_bootstrap(rr),'wins':sum(x['score']==1 for x in rr),
    'ties':sum(x['score']==.5 for x in rr),'losses':sum(x['score']==0 for x in rr)} for name,rr in all_pairs.items()}
 fallback=json.loads((ROOT_EVAL/'dev-selection/fallback-choice.json').read_text())
 report.update(objective_metrics=objective_summary,category_summaries=category_summary,all_pairwise_preferences=pair_summary,
  deployment_choice_from_dev=fallback['chosen_dev_variant'],dev_selection_used_test=False,
  review_implementation_note=provenance['method'])
 out=ROOT_EVAL/'test-results';out.mkdir()
 for name,value in [('bundle',bundle),('sheet',sheet),('key.private',pairkey),('reviews',reviews),('report',report),('per-case',records)]:
  ev.write_immutable(out/(name+'.json'),value,private=name=='key.private')
 with (out/'per-answer.csv').open('x',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
 print(json.dumps({'answer_summaries':report['answer_summaries'],'contrasts':report['contrasts'],'rechecks':report['rechecks'],
  'objective_metrics':objective_summary,'deployment_choice_from_dev':fallback['chosen_dev_variant']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
