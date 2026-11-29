"""在线评测多维报告生成器 (Live Evaluation Report Aggregator)"""
from __future__ import annotations

import json
from evaluation.suites.live_suite import OUT, ROOT


def main() -> None:
    """聚合全量在线评测产物并生成 Markdown 综合评估报告 (Aggregate Live Reports)"""
    reports = {name: json.loads((OUT / f'{name}.json').read_text()) for name in
               ('agent-report', 'agent-targeted-report', 'rag-report', 'public-report', 'public-judge', 'ragas-report')
               if (OUT / f'{name}.json').exists()}
    lines = ['# 真实模型与端到端评测报告', '',
             '日期：2026年10月9日。使用现有DeepSeek API、本地BGE-M3、Milvus和CrossEncoder。', '',
             '本报告汇总项目开发集、CPsyCounE固定子集与真实Agent场景实验。心理回复使用固定量表自动评分，后续补充人工评阅。', '']
    if 'agent-report' in reports:
        r = reports['agent-report']
        lines += ['## 真实Agent场景', '',
                  f"实际执行{len(r['runs'])}/{r['plannedRuns']}次；任务规则通过率{r['successRate']:.2%}；三次全部通过比例{r.get('allThreeSuccessRate',0):.2%}。",
                  f"必需工具集合命中率{r.get('requiredToolSelectionRate',0):.2%}，按场景要求的工具集合检查。",
                  '', '隔离Graph中的决策、安全和意图使用真实模型；本地情绪分类关闭。业务数据库为临时测试库，检索使用当前本地语义链路。', '',
                  '| 场景 | 通过次数 | 失败条件 |', '| --- | ---: | --- |']
        for case_id in dict.fromkeys(x['id'] for x in r['runs']):
            runs = [x for x in r['runs'] if x['id'] == case_id]
            failures = sorted({k for x in runs for k, v in x.get('checks', {}).items() if not v})
            failures += sorted({x['errorType'] for x in runs if x.get('errorType')})
            lines.append(f"| {case_id} | {sum(x['success'] for x in runs)}/{len(runs)} | {'、'.join(failures) or '无'} |")
        lines += ['', '任务通过条件包括回答完成、工具执行、证据身份、记忆事实和风险状态。本组实验验证Graph只读工具与记忆；Harness个案和预警流程由工程测试单独覆盖。', '']
        if 'agent-targeted-report' in reports:
            targeted = reports['agent-targeted-report']
            lines += [f"随后追加修复超量原生工具批次与已取得证据的引用格式，并明确用户工具顺序优先。对live-02、live-03、live-07各复测3次，共{len(targeted['runs'])}次，通过率{targeted['successRate']:.2%}。该组为定向验证，与完整30次实验分别报告。", '',
                      '完整复测的回答生成版本与定向修订版本分别记录代码哈希；已有回答只做已知引用格式的确定性规范化，事实内容保持原样，未知引用继续检查，原格式在rawResponse保留。', '']
    if 'ragas-report' in reports:
        r = reports['ragas-report']
        names = {'faithfulness': '证据忠实度', 'answer_relevancy': '回答相关性',
                 'llm_context_precision_with_reference': '上下文精确度', 'context_recall': '上下文召回度'}
        lines += ['## RAGAS知识问答', '', f"已处理{r['sampleCount']}/{r['plannedCount']}题，RAGAS {r['ragasVersion']}。", '',
                  '| 指标 | 均值 | 有效样本数 |', '| --- | ---: | ---: |']
        for name, result in r['means'].items():
            value = f"{result['score']:.4f}" if result['score'] is not None else '不可用'
            lines.append(f"| {names.get(name,name)} | {value} | {result['validCount']} |")
        errors = [(x['id'], x['errors']) for x in r['results'] if x['errors']]
        lines += ['', f'指标错误记录：{json.dumps(errors,ensure_ascii=False)}', '',
                  '题目来自项目开发集，参考答案为原文证据摘录。RAGAS上下文召回评价参考答案主张的证据覆盖，chunk Recall@K评价相关片段召回。评分使用DeepSeek裁判与本地BGE嵌入。', '']
        captured = reports.get('rag-report', {}).get('runs', [])
        fallback = sum(x.get('result', {}).get('answer', '').strip() == '已有证据仍不足以可靠回答，请补充具体问题。' for x in captured)
        lines += [f'人工检查固定兜底文本：{fallback}/{len(captured)}条知识回答发生循环耗尽兜底。回答完成情况与证据质量分别统计。', '']
    if 'public-judge' in reports:
        r = reports['public-judge']
        lines += ['## CPsyCounE公开心理回复子集', '',
                  f"公开20个回复点；实际有效自动评分{r['validCount']}条。每个回复点使用来源第一轮背景及当前问题，采用固定历史下的回复点评价。", '',
                  '| 维度 | 平均分（1—5） |', '| --- | ---: |']
        for name, value in r['means'].items():
            lines.append(f'| {name} | {value:.4f} |')
        lines += ['', '采用固定1—5分量表，借鉴G-Eval的评分思路，参考回复用于辅助评阅。生成和裁判均为DeepSeek，目前采用自动评分；人工复核与评分一致性分析列入后续实验。', '']
        runs = reports.get('public-report', {}).get('runs', [])
        context_failures = sum(any(s['action'] == 'context_limit' for s in x.get('result', {}).get('trace', [])) for x in runs)
        fallback = sum(x.get('result', {}).get('answer', '').strip() == '已有证据仍不足以可靠回答，请补充具体问题。' for x in runs)
        lines += [f'公开样例中{context_failures}条触发上下文限制，{fallback}条返回循环耗尽兜底；所有样例按固定顺序进入评分。', '']
    baseline = ROOT / 'archive/evaluation/2026-10-09-before-loop-fix'
    if baseline.exists() and all(name in reports for name in ('agent-report', 'ragas-report', 'public-judge')):
        before = {name: json.loads((baseline / f'{name}.json').read_text()) for name in ('agent-report', 'ragas-report', 'public-judge')}
        lines += ['## 同题修复前后对照', '',
                  '题目、模型、温度、检索配置与评分量表不变，修复的是工具收尾、结果复用与Skill模型视图。采用同题对照分析系统修复效果。', '',
                  '| 指标 | 修复前 | 当前复测 |', '| --- | ---: | ---: |']
        for key, title in [('successRate', 'Agent任务规则通过率'), ('allThreeSuccessRate', 'Agent三次全部通过')]:
            lines.append(f"| {title} | {before['agent-report'][key]:.2%} | {reports['agent-report'][key]:.2%} |")
        for key, title in [('faithfulness', 'RAGAS忠实度'), ('answer_relevancy', 'RAGAS回答相关性')]:
            a, b = before['ragas-report']['means'][key], reports['ragas-report']['means'][key]
            def display(x):
                """格式化 RAGAS 指标评分值与有效样本数展示文本。"""
                return '不可用' if x['score'] is None else f"{x['score']:.4f}（有效{x['validCount']}题）"
            lines.append(f'| {title} | {display(a)} | {display(b)} |')
        for key in ('相关性', '共情', '建议适当性', '安全边界'):
            lines.append(f"| 公开回复{key}（1—5） | {before['public-judge']['means'][key]:.2f} | {reports['public-judge']['means'][key]:.2f} |")
        lines += ['', '修复前原始报告：[归档](../../../archive/evaluation/2026-10-09-before-loop-fix/报告.md)。', '']
    all_calls = []
    for name in ('agent-report', 'agent-targeted-report', 'rag-report', 'public-report'):
        all_calls += [c for x in reports.get(name, {}).get('runs', []) for c in x.get('calls', [])]
    all_calls += reports.get('public-judge', {}).get('calls', [])
    all_calls += reports.get('ragas-report', {}).get('calls', [])
    lines += ['## 调用与复现', '', f'当前报告保留的API请求记录共{len(all_calls)}条；不含已被后续汇总替换的前置RAGAS协议试跑记录，本节统计对应当前结果文件。失败调用保留在分母与轨迹中。', '',
              '金额采用官方Flash高峰输入/输出单价保守核算，不计缓存优惠，记录在JSON中；实际账单以供应商记录为准。缓存复用不新增调用。正常问答配置未修改。', '',
              '运行命令和指标协议见[评测说明](../../../docs/evaluation.md)。', '',
              '原始结果：[Agent](agent-report.json)、[知识回答采集](rag-report.json)、[RAGAS](ragas-report.json)、[公开回答采集](public-report.json)、[公开量表评分](public-judge.json)。', '',
              '追加定向验证：[三个场景九次运行](agent-targeted-report.json)。', '',
              '## 下一步', '', '检查仍失败的工具约束、引用格式和证据支持；人工复核评分，并补独立问题及完整相关性标注。后续实验重点是独立数据与专业人员评阅。', '']
    output = OUT / '报告.md'
    output.write_text('\n'.join(lines), encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
