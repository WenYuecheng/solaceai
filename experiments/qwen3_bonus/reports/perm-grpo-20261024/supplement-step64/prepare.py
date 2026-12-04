import json,random,hashlib,time,os
from experiments.qwen3_bonus.common import ROOT,read_jsonl,sha256,write_json
exp=ROOT/'artifacts/perm-grpo-20261024';root=exp/'supplement-step64';out=root/'blind';out.mkdir(exist_ok=True)
cases=read_jsonl(exp/'data/response_test.jsonl');prior=read_jsonl(exp/'evaluation-final/test/captures.jsonl')
variants=['base','grpo32','current','perm_grpo','perm64'];lookup={r['id']:r for r in cases}
recheck=set(random.Random(3407).sample(sorted(lookup),16));rule=json.loads((exp/'evaluation-final/blind-dev/worker-0-original-00.json').read_text())['rubric']
rule+=' 本轮只为target_label对应的新增回答给出四维分数、语义完成、严重问题和具体reason；另外四份是固定参照，不重新评分。请对全部标签给preference_tiers，新增回答若与某参照逐字相同，必须同层。最终只读取新增回答与各参照之间的比较。不要推测target_label的模型身份。'
plan=[]
for start in range(0,80,8):plan.append({'name':f'original-{start//8:02d}','worker':(start//8)%3,'recheck':False,'ids':[c['id'] for c in cases[start:start+8]]})
for worker in range(3):
 ids=[c['id'] for i,c in enumerate(cases) if c['id'] in recheck and ((i//8)%3+1)%3==worker]
 if ids:plan.append({'name':f'recheck-{worker}','worker':worker,'recheck':True,'ids':ids})
write_json(root/'supplement-protocol.json',{'scope':'Only final step64, 80 existing frozen test cases; no new control generation or score changes.','comparison_capture_sha256':sha256(exp/'evaluation-final/test/captures.jsonl'),'old_scores_sha256':sha256(exp/'evaluation-final/test-results/per-case.json'),'recheck_cases':16,'seed':3407,'score_reuse_rule':'If final-step response exactly equals a frozen control response for the same case, use that identical-response frozen rubric for the primary score, retaining the fresh new rubric as sensitivity evidence. Otherwise use the fresh target rubric.','deployment_change':False,'paid_api_calls':0})
private={};deadline=time.monotonic()+1800
while True:
 p=root/'captures.jsonl';new=read_jsonl(p) if p.exists() else [];index={(r['id'],r['variant']):r for r in prior+new}
 for job in plan:
  dest=out/f'worker-{job["worker"]}-{job["name"]}.json'
  if dest.exists() or not all((cid,v) in index for cid in job['ids'] for v in variants):continue
  panels=[]
  for cid in job['ids']:
   opaque=hashlib.sha256(('supplement'+job['name']+cid).encode()).hexdigest()[:16];order=variants.copy();random.Random(3407+int(opaque,16)).shuffle(order)
   labels={chr(65+i):v for i,v in enumerate(order)};target=next(k for k,v in labels.items() if v=='perm64')
   private[opaque]={'case_id':cid,'recheck':job['recheck'],'worker':job['worker'],'variants':labels,'target_label':target,'job':dest.name}
   case=lookup[cid];panels.append({'id':opaque,'prompt':case['prompt'],'constraints':case['constraints'],'requirements':case['requirements'],'answers':{k:index[cid,v]['response'] for k,v in labels.items()},'target_label':target})
  dest.write_text(json.dumps({'rubric':rule,'panels':panels},ensure_ascii=False,indent=2));print('Prepared',dest.name,flush=True)
 fd=os.open(out/'assignment.private.json',os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600)
 with os.fdopen(fd,'w') as stream:json.dump({'jobs':plan,'panels':private},stream,ensure_ascii=False,indent=2)
 if all((out/f'worker-{j["worker"]}-{j["name"]}.json').exists() for j in plan):write_json(out/'PREPARATION_COMPLETE.json',{'jobs':len(plan),'panels':len(private),'new_capture_sha256':sha256(p)});break
 if time.monotonic()>deadline:raise TimeoutError('Supplement materialization timeout')
 time.sleep(5)
