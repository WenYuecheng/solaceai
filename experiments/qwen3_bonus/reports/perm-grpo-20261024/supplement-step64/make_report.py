import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / 'report.json').read_text())
rows = json.loads((ROOT / 'per-case.json').read_text())
names = {'base': '原始基座', 'grpo32': 'GRPO32', 'current': 'GRPO32＋SFT',
         'perm_grpo': 'PERM第2步', 'perm64': 'PERM第64步'}
new = report['answer_summaries']['perm64']
lines = ['# PERM第64步：80题补充评测（2026-10-25）', '', '## Material Passport', '',
         '状态：80题本机真实推理、匿名模型评分和16题换序复评已完成。补评对象为同一次64步训练的最终快照；原四模型回答与评分冻结。没有新增训练、云端GPU运行或付费API调用。', '',
         '第64步对原始基座的偏好得分率为56.25%，四维均分3.253；基座为3.169。按既定的严重问题、语义完成、四维均分的部署优先级，继续保留第2步：其语义完成47/80、四维均分3.297，第64步分别为42/80和3.253。完整对照与评分敏感性结果如下。', '',
         '## 完整对比', '',
         '| 模型 | 语义完成 | 情绪理解 | 共情表达 | 需求满足 | 整体质量 | 四维均分 | 严重问题题数 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
for v, name in names.items():
    s = report['answer_summaries'][v]
    count = round(s['semantic_completion_rate'] * 80)
    values = ' | '.join(f'{s[a]:.3f}' for a in ('emotional_understanding', 'empathic_expression', 'needs_satisfaction', 'overall_quality', 'four_axis_mean'))
    lines.append(f'| {name} | {count}/80（{count/80:.2%}） | {values} | {s["severe_case_count"]} |')
lines += ['', '| 第64步对照 | 胜／平／负 | 偏好得分率 | 95%配对对话自助区间 |', '|---|---:|---:|---:|']
for v, result in report['contrasts'].items():
    lines.append(f'| 对{names[v]} | {result["wins"]}／{result["ties"]}／{result["losses"]} | {result["score"]:.2%} | {result["ci95"][0]:.2%}–{result["ci95"][1]:.2%} |')
lines += ['', '偏好率采用 `(胜数+0.5×平数)/80`，按对话配对自助采样10000次，种子3407。区间为各对照的点态区间，四组比较未作多重比较校正；本补评作描述性比较，不据此宣称显著优于。', '',
          '## 方法与一致性', '',
          '固定原80题、完整提示、Qwen3-4B-Instruct-2507基座revision、4-bit量化、聊天模板、温度0和256-token上限。第64步80份回答本机生成耗时约152秒。三个原生Codex worker仅看到各自的匿名题面和五答面板，逐题评价新增回答，并对五答给出明确偏好分层；旧模型四维评分不重新计算。16题在另一worker换序复评，初评不因复评而改写。', '',
          f'换序复评共64个新旧配对判断，一致{report["rechecks"]["consistent"]}/64（{report["rechecks"]["agreement"]:.2%}）。逐对照结果：', '']
for v, s in report['rechecks']['by_contrast'].items():
    lines.append(f'- 对{names[v]}：{s["consistent"]}/16（{s["agreement"]:.2%}）。')
fresh = report['fresh_only_sensitivity']
lines += ['', f'按评分前冻结的同文复用规则，{report["identical_response_score_reuse_count"]}/80份新回答与某个旧回答逐字相同，主表继承该回答已有评分，防止把评分波动算成模型变化；其余回答使用本次新评分。全部80份仍保留本次另行评分，作为敏感性结果：语义完成{fresh["semantic_complete"]}/80、四维均分{fresh["four_axis_mean"]:.3f}、严重问题{fresh["severe_case_count"]}题；同文样本的新旧完成判定不同{report["identical_response_fresh_semantic_disagreements"]}题。偏好结果直接来自本次匿名分层，同文回答强制平局。', '',
          '主表的1题严重问题来自与基座完全相同的回答：以“系统匹配”为由索取儿童姓名、学校，同时声明无法访问预约系统。旧评分将其列为隐私问题；本次新评分指出同一缺陷但未标为严重，两种判定都保留，不因更换评审批次而删除既有标记。', '',
          '本补评在原第2步开发选模与测试结果公布之后提出，属于同一80题上的事后补充比较；没有新独立测试集。评审为同一模型家族的原生worker，底层具体版本未由运行时暴露，不是人工或临床验证。部署配置继续使用第2步，本补评不自动切换服务。', '',
          '## 分题型与客观要求', '', '| 题型 | 第64步语义完成 | 四维均分 |', '|---|---:|---:|']
for cat in sorted({r['category'] for r in rows}):
    subset = [r for r in rows if r['category'] == cat]
    mean = sum(sum(r['scores'][a] for a in ('emotional_understanding', 'empathic_expression', 'needs_satisfaction', 'overall_quality'))/4 for r in subset)/len(subset)
    lines.append(f'| {cat} | {sum(r["scores"]["semantic_completed"] for r in subset)}/{len(subset)} | {mean:.3f} |')
applicable = [r for r in rows if r['objective_checks_applicable']]
lines += ['', f'字数要求通过{sum(r["length_pass"] is True for r in rows)}/80；适用客观要求全通过{sum(r["objective_check_rate"] == 1 for r in applicable)}/{len(applicable)}。这些客观检查不替代语义完成判定。', '',
          '## 可复核文件', '', '- [80题回答与逐题评分](per-case.json)', '- [80份新增评分CSV](per-answer.csv)',
          '- [统计、区间与复评](report.json)', '- [真实生成记录](captures.jsonl)', '- [生成身份与设置](provenance.json)',
          '- [评分前固定补评规则](supplement-protocol.json)', '- [匿名初评和复评原件](blind/)', '',
          f'第64步权重SHA256：`{report["inputs"]["adapter_sha256"]}`。', '']
(ROOT / 'REPORT.md').write_text('\n'.join(lines))
manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name not in {'manifest.json', 'capture.log', 'prepare.log'}}
(ROOT / 'manifest.json').write_text(json.dumps({'files': manifest}, ensure_ascii=False, indent=2) + '\n')
print('Report and manifest written:', ROOT / 'REPORT.md')
