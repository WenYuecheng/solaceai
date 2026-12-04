"""One-off analysis of frozen, completed PERM run; no model loading or network."""
from pathlib import Path
import json, math, statistics, csv, hashlib
from experiments.qwen3_bonus.common import ROOT, sha256, read_jsonl
from experiments.qwen3_bonus.perm_evaluation import plot_training_logs

ROOT_RUN=ROOT/'artifacts/perm-grpo-20261024'
RUN=ROOT_RUN/'runtime-18303-final/run'
OUT=ROOT_RUN/'evaluation-final/resource-reward'
METHODS=('original','calibrated','arithmetic','harmonic')
logs=read_jsonl(RUN/'steps.jsonl');rollouts=read_jsonl(RUN/'rollouts.jsonl')
assert [r['step'] for r in logs]==list(range(1,65))
assert len(rollouts)==64 and sum(len(r['records']) for r in rollouts)==512
assert all(math.isfinite(float(v)) for r in logs for v in r['metrics'].values())
training=json.loads((RUN/'training_result.json').read_text());watchdog=json.loads((RUN/'watchdog_result.json').read_text())
shutdown=json.loads((ROOT_RUN/'shutdown-receipt.json').read_text())
assert training['trained'] and training['steps']==training['last_saved_step']==64 and watchdog['training_returncode']==0
reports={}
for path in sorted(RUN.glob('calibration-target-*.json')):
 r=json.loads(path.read_text());label='1.7B' if '1.7B' in r['model']['repo_id'] else '0.6B';reports[label]=(path,r)
assert set(reports)=={'1.7B','0.6B'}
rank=lambda pair: 'a' if pair['score_a']>pair['score_b'] else 'b' if pair['score_b']>pair['score_a'] else 'tie'
calibration={};pairs_out=[]
for model,(path,report) in reports.items():
 indexed={m:{r['id']:r for r in report['methods'][m]['pairs']} for m in METHODS}
 assert len(indexed['original'])==20 and all(set(indexed[m])==set(indexed['original']) for m in METHODS)
 changed={m:[identity for identity in indexed[m] if rank(indexed[m][identity])!=rank(indexed['original'][identity])] for m in METHODS}
 raw={r['id']:r for r in report['raw_ordering']}
 for identity in indexed['original']:
  row={'model':model,'id':identity,'expected':indexed['original'][identity]['expected']}
  for m in METHODS:
   pair=indexed[m][identity];row[m]={'score_a':pair['score_a'],'score_b':pair['score_b'],'ranking':rank(pair),'expected_margin':(pair['score_a']-pair['score_b'])*(1 if pair['expected']=='a' else -1),'group_gate':pair['group_gate']}
  row['raw_a']=raw[identity]['raw_a'];row['raw_b']=raw[identity]['raw_b'];row['components_before_gate']=raw[identity]['records_before_gate'];row['components_after_gate']=raw[identity]['records_after_gate'];pairs_out.append(row)
 bench=report['benchmark'];valid_times=[r['seconds'] for r in bench['timings'] if not r['skipped_invalid']]
 calibration[model]={'repo_id':report['model']['repo_id'],'revision':report['model']['revision'],'calibration_sha256':sha256(path),'gate':report['gate'],'methods':{m:{'gate':report['methods'][m]['gate'],'ranking_changes_vs_original':changed[m],'mean_expected_pair_margin':statistics.mean(row[m]['expected_margin'] for row in pairs_out if row['model']==model)} for m in METHODS},'normalization':{'median':report['median'],'iqr':report['iqr'],'valid_raw_count':report['valid_raw_count']},'cpu':{'fp32':True,'torch_threads':bench['torch_threads'],'peak_process_rss_bytes':bench['peak_process_rss_bytes'],'peak_process_rss_gib':bench['peak_process_rss_bytes']/1024**3,'scored_valid_answers':len(valid_times),'calibration_answer_seconds_sum':sum(valid_times),'longest_eight_seconds_sum':sum(r['seconds'] for r in bench['eight_longest']),'seconds_per_response_conservative':bench['seconds_per_response_conservative'],'projected_512_answer_seconds_from_calibration':512*bench['seconds_per_response_conservative']},'composition_changes':{'applicable_pairs':sum(any(c['constraint_applicable'] for c in r['records_before_gate']) for r in report['raw_ordering']),'both_invalid_pairs':sum(all(c['invalid'] for c in r['records_before_gate']) for r in report['raw_ordering']),'gated_pairs':sum(any(c['group_gate'] for c in r['records_after_gate']) for r in report['raw_ordering'])}}
left={r['id']:r for r in pairs_out if r['model']=='1.7B'};right={r['id']:r for r in pairs_out if r['model']=='0.6B'}
model_rank_changes={m:[identity for identity in left if left[identity][m]['ranking']!=right[identity][m]['ranking']] for m in METHODS}
metric=lambda name:[r['metrics'][name] for r in logs]
records=[rec for row in rollouts for rec in row['records']]
resource={'completed_steps':64,'training_responses':len(records),'prompt_count':len(records)//2,'cumulative_train_driver_seconds':logs[-1]['elapsed_seconds'],'step_seconds_sum':sum(metric('timing_s/step')),'step_seconds_mean':statistics.mean(metric('timing_s/step')),'step_seconds_median':statistics.median(metric('timing_s/step')),'step_seconds_min':min(metric('timing_s/step')),'step_seconds_max':max(metric('timing_s/step')),'cpu_reward_seconds_sum':sum(metric('timing_s/cpu_reward')),'cpu_reward_seconds_mean_per_step':statistics.mean(metric('timing_s/cpu_reward')),'actor_update_seconds_sum':sum(metric('timing_s/update_actor')),'actor_update_seconds_mean_per_step':statistics.mean(metric('timing_s/update_actor')),'generation_seconds_sum':sum(metric('timing_s/gen')),'actor_kl_loss_first':metric('actor/kl_loss')[0],'actor_kl_loss_last':metric('actor/kl_loss')[-1],'grad_norm_min':min(metric('actor/grad_norm')),'grad_norm_max':max(metric('actor/grad_norm')),'nonfinite_metrics':False,'invalid_answers':sum(r['rewards']['invalid'] for r in records),'applicable_objective_check_answers':sum(r['rewards']['constraint_applicable'] for r in records),'group_gated_answers':sum(r['rewards']['group_gate'] for r in records),'possibly_truncated_answers':sum(r['possibly_truncated'] for r in records),'snapshot_steps':[2,8,16,24,32,40,48,56,64],'checkpoint_timing_note':'checkpoint_events.jsonl was excluded by the bounded collection tool; saved-step events were verified by parent remotely. No per-checkpoint time is synthesized here.','memory_note':'perf/cpu_memory_used_gb is whole-host memory, not this container. Eligibility uses initialized_resources.json cgroup measurements.'}
summary={'material_passport':{'type':'experiment_result','mode':'run','status':'VERIFIED','task':'Source-bound reward ablation and resource evidence, completed native PERM-GRPO run','network_calls':0,'model_calls':0,'human_quality_review':False},'selected_model':'1.7B','calibration':calibration,'reward_model_change_rankings':model_rank_changes,'interpretation':{'mechanism_evidence':'At fixed reward model, all four recipes retain identical pairwise rankings on these 20 calibration pairs. Changed scalar margins demonstrate the implemented combination, not a measured ranking gain or causal downstream mechanism benefit.','rm_evidence':'0.6B and 1.7B differ on one pair in each recipe. This is a model change effect in this calibration sample, separate from reward composition.','training_evidence':'One response-LoRA run; no reward-recipe training ablation was run. Final model comparison identifies the whole recipe effect only.'},'training_resources':resource,'cost':{'gpu_hourly_yuan':2,'gpu_uptime_yuan_estimate':shutdown['gpu_uptime_cost_yuan_estimate'],'preparation_previous_attempt_allowance_yuan':shutdown['preparation_and_previous_attempt_allowance_yuan'],'total_with_allowance_yuan_estimate':shutdown['total_with_allowance_yuan_estimate'],'budget_yuan':20,'actual_provider_bill_reconciled':False,'cloud_state_verified':shutdown['cloud_state_verified']},'source_files':{str(p.relative_to(ROOT_RUN)):sha256(p) for p in [RUN/'steps.jsonl',RUN/'rollouts.jsonl',RUN/'training_result.json',RUN/'watchdog_result.json',RUN/'initialized_resources.json',RUN/'launch.json',RUN/'reward_selection.json',ROOT_RUN/'shutdown-receipt.json',*(p for p,r in reports.values())]},'analysis_code_sha256':sha256(Path(__file__))}
figures=plot_training_logs(logs,OUT/'figures',rollouts=rollouts)
summary['figures']=figures
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
(OUT/'calibration-pairs.json').write_text(json.dumps(pairs_out,ensure_ascii=False,indent=2)+'\n')
with (OUT/'calibration-pairs.csv').open('w',newline='') as stream:
 fields=['model','id','expected']+[m+'_'+k for m in METHODS for k in ['score_a','score_b','ranking','expected_margin']]
 writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
 for row in pairs_out:writer.writerow({**{k:row[k] for k in ['model','id','expected']},**{m+'_'+k:row[m][k] for m in METHODS for k in ['score_a','score_b','ranking','expected_margin']}})
lines=['## Material Passport','','- 类型：已完成实验的奖励机制与资源证据；状态 VERIFIED。','- 输入：已冻结校准、64步真实训练日志及平台关机记录；本次分析不调用模型、不访问网络。','- 语义与心理支持质量由单独的匿名回答评测检验，本文件不代替质量结论。','','## 固定奖励模型的四种奖励组合','','|奖励模型|原奖励|校准偏好|算术组合|调和组合|任务交付子集|组合引起的排序变化|','|---|---:|---:|---:|---:|---:|---:|']
for model in ['1.7B','0.6B']:
 r=calibration[model];lines.append('|'+model+'|'+ '|'.join(str(r['methods'][m]['gate']['correct'])+'/20' for m in METHODS)+'|'+str(r['gate']['task_delivery_correct'])+'/8|0/20|')
lines+=['','在同一批20对回答上，组合方式改变了奖励幅度，但没有改变任一对的排序。因此本批校准支持奖励实现、冻结与门槛验收，不能单独证明调和组合带来了排序提升或下游质量提升。不同奖励模型之间有1对排序不同，属于更换评分模型的影响，应与组合方式分开解释。','', '逐对原始分数、归一化偏好、约束适用性、组合分数、门控及排序见 calibration-pairs.json / .csv。','', '## 真实训练与成本','','|项目|记录|','|---|---:|',f"|完成更新 / 回答数|64 / {len(records)}|",f"|每步耗时，中位数|{resource['step_seconds_median']:.2f}秒|",f"|CPU评分合计|{resource['cpu_reward_seconds_sum']:.2f}秒|",f"|Actor更新合计|{resource['actor_update_seconds_sum']:.2f}秒|",f"|步骤计时合计|{resource['step_seconds_sum']:.2f}秒|",f"|驱动累计时间（含初始化等）|{resource['cumulative_train_driver_seconds']:.2f}秒|",f"|无效 / 可能截断回答|{resource['invalid_answers']} / {resource['possibly_truncated_answers']}|",f"|适用客观要求的回答 / 双方失败门控回答|{resource['applicable_objective_check_answers']} / {resource['group_gated_answers']}|",f"|GPU实例运行费用估算|¥{shutdown['gpu_uptime_cost_yuan_estimate']:.2f}|",f"|前期与旧尝试预留|¥{shutdown['preparation_and_previous_attempt_allowance_yuan']:.2f}|",f"|合计估算 / 总预算|¥{shutdown['total_with_allowance_yuan_estimate']:.2f} / ¥20|",'', '费用为容器启动时间推算并加入前期预留，尚未逐项核销平台账单；平台状态已独立核实为“已关机”。','','## CPU候选测量','','|模型|CPU线程|进程峰值RSS|最长8条保守单条耗时|按512条外推|','|---|---:|---:|---:|---:|']
for model in ['1.7B','0.6B']:
 c=calibration[model]['cpu'];lines.append(f"|{model}|{c['torch_threads']}|{c['peak_process_rss_gib']:.2f}GiB|{c['seconds_per_response_conservative']:.3f}秒|{c['projected_512_answer_seconds_from_calibration']:.1f}秒|")
lines+=['','候选评分外推与实际训练评分时间分列：训练回答长度和运行线程环境不同，外推不是实际总耗时。训练选用1.7B满足已冻结的优先级和门槛，并不将本批20对校准解释为它优于0.6B。','','## 可复核图表','','figures/ 下四张图均来自真实记录的累计训练时间，缺失项保留为缺失，不补造。完整数值与源文件SHA256见 summary.json。', '本地采集未包含 checkpoint_events.jsonl，因此此处不填造逐次保存耗时；checkpoint计时由父任务另行保留的远程验收记录支撑。','']
(OUT/'evidence.md').write_text('\n'.join(lines))
print(json.dumps({'output':str(OUT),'steps':len(logs),'responses':len(records),'calibration_models':list(calibration),'model_ranking_changes':model_rank_changes,'figures':list(figures['figures']),'missing':figures['missing'],'cost':summary['cost']},ensure_ascii=False))
