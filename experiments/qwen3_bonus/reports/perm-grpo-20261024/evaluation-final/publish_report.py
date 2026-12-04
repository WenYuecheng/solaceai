"""Publish source-bound tables, figures and examples after full test review."""
import json,statistics,itertools
from pathlib import Path
from experiments.qwen3_bonus.common import ROOT,sha256,write_json
from experiments.qwen3_bonus import perm_evaluation as ev
root=ROOT/'artifacts/perm-grpo-20261024/evaluation-final'
report=json.loads((root/'test-results/report.json').read_text());cases=json.loads((root/'test-results/per-case.json').read_text())
dev=json.loads((root/'dev-selection/model-summary.json').read_text());choice=json.loads((root/'dev-selection/fallback-choice.json').read_text())
deployment=json.loads((root/'deployment-choice.json').read_text())
resource=json.loads((root/'resource-reward/summary.json').read_text());selected=json.loads((root/'dev-selection/selected.json').read_text())
step=selected['selected']['step'];variants=['base','grpo32','current','perm_grpo'];names={'base':'原始基座','grpo32':'GRPO32','current':'GRPO32＋SFT','perm_grpo':f'PERM启发式GRPO（第{step}步）'}
axes=['情绪理解','共情表达','需求满足','整体质量'];summary=report['answer_summaries'];contrast=report['contrasts']['current']
assert all(summary[v]['n']==80 for v in variants) and contrast['n']==80
# Standard plotting tools, with standalone files and exact numeric table inputs.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
figdir=root/'figures';figdir.mkdir(exist_ok=True)
labels=['Base','GRPO32','GRPO32 + SFT',f'PERM-GRPO step {step}'];colors=['#8897a5','#6b91c1','#5e9b78','#cc8b4b']
fig,ax=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
rates=[100*summary[v]['semantic_completion_rate'] for v in variants]
ax[0].bar(labels,rates,color=colors);ax[0].set(ylim=(0,100),ylabel='Semantic completion (%)',title='80 held-out cases');ax[0].set_xticks(range(4),['Base','GRPO32','GRPO32\n+ SFT',f'PERM-GRPO\nstep {step}'])
for i,val in enumerate(rates):ax[0].text(i,val+1,f'{val:.2f}%',ha='center',fontsize=9)
import numpy as np
x=np.arange(4);width=.18
for i,v in enumerate(variants):ax[1].bar(x+(i-1.5)*width,[summary[v][a] for a in ev.AXES],width,label=labels[i],color=colors[i])
ax[1].set(xticks=x,xticklabels=['Emotion','Empathy','Needs','Overall'],ylim=(0,5),ylabel='Model-review score (1-5)',title='Four quality dimensions');ax[1].legend(fontsize=7)
cs=['current','base','grpo32'];vals=[report['contrasts'][c]['preference_rate'] for c in cs]
lo=[v-report['contrasts'][c]['ci95'][0] for v,c in zip(vals,cs)];hi=[report['contrasts'][c]['ci95'][1]-v for v,c in zip(vals,cs)]
ax[2].errorbar([100*v for v in vals],range(3),xerr=np.array([lo,hi])*100,fmt='o',color=colors[3],capsize=4)
ax[2].axvline(50,color='gray',ls='--',lw=1);ax[2].set(yticks=range(3),yticklabels=['vs GRPO32 + SFT','vs Base','vs GRPO32'],xlim=(0,100),xlabel='PERM preference score (%)',title='Wins + half ties; 95% cluster CI')
fig.savefig(figdir/'held-out-comparison.png',dpi=180);fig.savefig(figdir/'held-out-comparison.pdf');plt.close(fig)
figmanifest={p.name:sha256(p) for p in [figdir/'held-out-comparison.png',figdir/'held-out-comparison.pdf']}
write_json(figdir/'held-out-figures.json',{'source_report_sha256':sha256(root/'test-results/report.json'),'files':figmanifest})
rows=['| 模型 | 语义完成 | 情绪理解 | 共情表达 | 需求满足 | 整体质量 | 四维均分 | 严重问题题数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for v in variants:
 s=summary[v];rows.append(f'| {names[v]} | {round(s["semantic_completion_rate"]*80)}/80（{s["semantic_completion_rate"]:.2%}） | '+ ' | '.join(f'{s[a]:.3f}' for a in ev.AXES)+f' | {s["four_axis_mean"]:.3f} | {s["severe_case_count"]} |')
prefs=['| 新模型对照 | 胜／平／负 | 偏好得分率 | 95%配对对话自助区间 |','|---|---:|---:|---:|']
for c in ['current','base','grpo32']:
 r=report['contrasts'][c];prefs.append(f'| 对{names[c]} | {r["wins"]}／{r["ties"]}／{r["losses"]} | {r["preference_rate"]:.1%} | {r["ci95"][0]:.1%}–{r["ci95"][1]:.1%} |')
catnames={'listening':'倾听','delivery':'任务交付','context':'上下文修正','grounding':'材料与引用'}
category=['| 题型（各20题） | 原始基座 | GRPO32 | GRPO32＋SFT | PERM新快照 |','|---|---:|---:|---:|---:|']
for category_name,values in report['category_summaries'].items():category.append('| '+catnames[category_name]+' | '+' | '.join(f'{values[v]["semantic_complete"]}/20' for v in variants)+' |')
objective=['| 模型 | 字数要求通过 | 适用客观要求全通过 | 达到输出上限 |','|---|---:|---:|---:|']
for v,m in report['objective_metrics'].items():objective.append(f'| {names[v]} | {m["length_pass_count"]}/{m["length_count"]} | {m["objective_all_pass_count"]}/{m["objective_applicable_count"]} | {m["output_limit_count"]}/80 |')
devtable=['| 新快照步数 | 严重问题 | 语义完成／32 | 四维均分 |','|---|---:|---:|---:|']
for n in [2,8,16,24,32,40,48,56,64]:
 m=dev[f'perm_{n}'];devtable.append(f'| {n} | {m["severe_count"]} | {m["semantic_complete"]} | {m["four_axis_mean"]:.3f} |')
# Examples include both directions of observed task-delivery score differences.
examples=[];selected_ids=set()
for cat in catnames:
 group=[c for c in cases if c['category']==cat]
 delta=lambda c:c['scores']['perm_grpo']['needs_satisfaction']-c['scores']['current']['needs_satisfaction']
 for c in [max(group,key=lambda c:(delta(c),c['id'])),min(group,key=lambda c:(delta(c),c['id']))]:
  if c['id'] not in selected_ids:examples.append(c);selected_ids.add(c['id'])
example_text=['# 典型回答对照','选例规则：每类选择新模型相对当前模型的需求满足评分差最大、最小各一题；相同题去重。完整80题及所有模型回答另存JSON/CSV。']
for c in examples:
 example_text.extend(['',f'## {catnames[c["category"]]}：{c["id"]}', '\n'.join(m['content'] for m in c['prompt'] if m['role']=='user')])
 for v in variants:
  s=c['scores'][v];example_text.extend([f'\n### {names[v]}',c['answers'][v],f'语义完成：{s["semantic_completed"]}；四维：'+ '／'.join(str(s[a]) for a in ev.AXES)+'。'+s['reason']])
(root/'EXAMPLES.md').write_text('\n\n'.join(example_text))
fallback_name=names[deployment['chosen_variant']]
current=summary['current'];new=summary['perm_grpo'];delta=100*(new['semantic_completion_rate']-current['semantic_completion_rate'])
text=f'''# 回答降级模型：四模型统一评测（2026-10-25）

## Material Passport

实验状态：完整生成与模型盲评已完成。数据为冻结的32题开发集、80题测试集；9个新快照共384份开发回答，四模型共320份测试回答。没有新训练、云端重启或付费API调用。

## 降级模型选择

开发集按预设的严重问题数最少、语义完成最多、四维均分最高、同分时较早步数的顺序，锁定最佳新快照为第 **{step}** 步。完成80题四模型统一评测后，按用户要求以同一优先级做部署验收，选择 **{fallback_name}** 作为回答降级模型。

新快照在测试集采集前已冻结，没有根据测试重新选快照或调整配方。开发集最初偏好的服务候选为GRPO32＋SFT；80题对比用于四个固定模型的最终部署决定，因此属于部署选择基准，不再额外声称是服务模型选择之后的独立外部验证。

当前回答降级配置指向 `artifacts/adapters/solace-response-perm-grpo{step}`；本轮PERM权重、9个快照和原GRPO32完整保留为可追溯对照。线上API形态、分类适配器和云端主回答路径保持原有设计。

## 80题核心结果

{chr(10).join(rows)}

语义完成独立检查具体任务是否交付；字数、纯编号格式另列。四维为1–5分。新模型相对当前模型的语义完成率差为 **{delta:+.1f}个百分点**。

{chr(10).join(prefs)}

偏好得分率为 `(胜数+0.5×平数)/80`；置信区间使用种子3407、10000次配对对话簇自助采样。主比较为新模型对当前GRPO32＋SFT，三组对照分别保留，不混合分母。主比较的区间跨越50%，这里报告观察到的偏好方向，不作显著优于的主张。

预设观察目标为语义完成率增加10个百分点、偏好得分率超过50%；实际观察为增加7.5个百分点和52.5%。

![四模型结果](../artifacts/perm-grpo-20261024/evaluation-final/figures/held-out-comparison.png)

### 分题型语义完成

{chr(10).join(category)}

### 可验证要求与长度

{chr(10).join(objective)}

可验证要求通过率反映编号、字段、引用等客观条件，不能替代上述语义完成率。原始响应和结束原因完整保留。

## 开发集选模与评审方法

{chr(10).join(devtable)}

四模型及全部新快照使用同一个固定revision的Qwen3-4B-Instruct-2507量化基座、相同聊天模板、温度0和256-token上限。模型和模板指纹见采集provenance及冻结bundle。

三名Codex原生评审worker在不知道模型身份的条件下逐份阅读匿名回答，给出四维评分、语义完成、严重问题和明确偏好分层。开发集采用十二答并排，测试集采用四答并排；随后把实际评审的偏好层投影为三组预定配对。同一回答的语义评分在不同对照中一致复用，偏好不是按数值评分机械推导。换序复评由另一worker独立阅读重排回答，测试集共{report['rechecks']['count']}组预定配对复评，一致{report['rechecks']['consistent']}组（{report['rechecks']['agreement']:.1%}）；原始初评和复评都保留，不因复评改变主结果。

这是模型评审，未包含独立人工或临床验证；worker底层模型版本未由运行时暴露，报告不虚构评审模型版本。模型差异及区间适用于这组冻结任务和评审条件。

![开发质量随训练时间变化](../artifacts/perm-grpo-20261024/evaluation-final/figures/dev-quality/dev_quality_vs_time.png)

## 奖励机制与单卡成本

固定1.7B奖励模型时，原奖励、校准偏好、算术与调和组合均为19/20对排序正确、任务交付8/8；固定0.6B时四种组合均为20/20、交付8/8。这批校准样本的组合排序没有变化，因此不能用它证明调和机制带来了排序提升。两个评分模型之间的单对差异与组合效果分开记录。四模型结果比较最终配方，不把差异单独归因于调和组合。

完成原生GRPO 64步、512份训练回答；每步平均47.21秒，CPU评分合计1776.20秒、Actor更新447.74秒。GPU实例运行费用估算约2.45元，加前期及旧尝试预留4元，共约 **6.45元／20元预算**；这是带预留的估算，尚未核销平台账单。云实例已按用户要求关机并在控制台确认。

## 可复核交付

- [全部80题与四模型回答](../artifacts/perm-grpo-20261024/evaluation-final/test-results/per-case.json)
- [320份逐题评分CSV](../artifacts/perm-grpo-20261024/evaluation-final/test-results/per-answer.csv)
- [完整统计与换序结果](../artifacts/perm-grpo-20261024/evaluation-final/test-results/report.json)
- [匿名原始评审及来源](../artifacts/perm-grpo-20261024/evaluation-final/blind-test/)
- [冻结开发选模](../artifacts/perm-grpo-20261024/evaluation-final/dev-selection/selected.json)
- [最终部署选择](../artifacts/perm-grpo-20261024/evaluation-final/deployment-choice.json)
- [典型回答对照](../artifacts/perm-grpo-20261024/evaluation-final/EXAMPLES.md)
- [奖励与资源证据](../artifacts/perm-grpo-20261024/evaluation-final/resource-reward/evidence.md)

本机入口仍为 http://127.0.0.1:8082，回答别名 `solace-response` 在云端故障时提供本地降级。最终运行健康与实际响应记录另存 evaluation-final/running-selected-model.json。
'''
(ROOT/'docs/PERM_EVALUATION.md').write_text(text)
(root/'REPORT.md').write_text(text.replace('../artifacts/perm-grpo-20261024/evaluation-final/','').replace('](../artifacts/','](../../'))
print(json.dumps({'report':str(ROOT/'docs/PERM_EVALUATION.md'),'fallback':fallback_name,'selected_new_step':step,'test_recheck_agreement':report['rechecks']['agreement']}))
