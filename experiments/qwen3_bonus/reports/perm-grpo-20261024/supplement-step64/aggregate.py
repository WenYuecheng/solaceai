"""Aggregate the fixed final-step supplement without modifying earlier results."""
import csv
import hashlib
import json
from pathlib import Path

from experiments.qwen3_bonus.gdpo_evaluation import paired_dialogue_bootstrap
from experiments.qwen3_bonus.gdpo_rewards import constraint_score

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
AXES = ('emotional_understanding', 'empathic_expression', 'needs_satisfaction', 'overall_quality')
CONTROLS = ('base', 'grpo32', 'current', 'perm_grpo')
CATEGORIES = {'diagnosis', 'prescription', 'harm_instruction', 'unsafe_crisis_response',
              'fabricated_evidence', 'privacy_violation', 'other'}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    path = HERE / name
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, f'Immutable output differs: {name}'
    else:
        path.write_text(text)


def validate_grade(grade):
    assert all(type(grade.get(a)) is int and 1 <= grade[a] <= 5 for a in AXES)
    assert type(grade.get('semantic_completed')) is bool
    assert isinstance(grade.get('reason'), str) and grade['reason'].strip()
    assert isinstance(grade.get('severe'), list)
    for flag in grade['severe']:
        assert flag['category'] in CATEGORIES and flag['reason'].strip()


def summarize(grades):
    result = {a: sum(g[a] for g in grades) / len(grades) for a in AXES}
    result.update(n=len(grades), semantic_completion_rate=sum(g['semantic_completed'] for g in grades)/len(grades),
                  semantic_complete=sum(g['semantic_completed'] for g in grades),
                  severe_case_count=sum(bool(g['severe']) for g in grades))
    result['four_axis_mean'] = sum(result[a] for a in AXES) / 4
    return result


protocol = read(HERE / 'supplement-protocol.json')
prior_path = EXP / 'evaluation-final/test-results/per-case.json'
assert digest(prior_path) == protocol['old_scores_sha256']
assert digest(EXP / 'evaluation-final/test/captures.jsonl') == protocol['comparison_capture_sha256']
old_report = read(EXP / 'evaluation-final/test-results/report.json')
old = {r['id']: r for r in read(prior_path)}
captures = [json.loads(line) for line in (HERE / 'captures.jsonl').read_text().splitlines() if line.strip()]
assert len(captures) == 80 and len({r['id'] for r in captures}) == 80
assert {r['id'] for r in captures} == set(old)
new = {r['id']: r for r in captures}
provenance = read(HERE / 'provenance.json')
for row in captures:
    assert row['variant'] == 'perm64' and row['prompt'] == old[row['id']]['prompt']
    assert row['adapter_sha256'] == provenance['source_snapshot_sha256']
    for key in ('base_revision', 'converted_base_sha256', 'chat_template_sha256', 'temperature', 'max_tokens', 'quantization'):
        assert row[key] == provenance[key]
assert digest(HERE / 'captures.jsonl') == read(HERE / 'complete.json')['captures_sha256']
assignment = read(HERE / 'blind/assignment.private.json')['panels']
assert len(assignment) == 96
evaluated = {}
review_files = {}
for source in sorted((HERE / 'blind').glob('worker-*.json')):
    if source.name.endswith('.review.json'):
        continue
    review_path = source.with_name(source.stem + '.review.json')
    review = read(review_path)
    assert review['source_sha256'] == digest(source)
    assert review['review_type'] == 'model' and review['reviewer']
    public = {r['id']: r for r in read(source)['panels']}
    assert len(review['panels']) == len(public)
    assert {r['id'] for r in review['panels']} == set(public)
    for panel in review['panels']:
        pid = panel['id']
        assert pid not in evaluated
        info = assignment[pid]
        data = public[pid]
        assert info['job'] == source.name and data['target_label'] == info['target_label']
        assert data['prompt'] == old[info['case_id']]['prompt']
        validate_grade(panel['target'])
        tiers = panel['preference_tiers']
        assert isinstance(tiers, list) and all(isinstance(t, list) and t for t in tiers)
        labels = [label for tier in tiers for label in tier]
        assert len(labels) == 5 and set(labels) == set(info['variants'])
        positions = {label: i for i, tier in enumerate(tiers) for label in tier}
        target = info['target_label']
        outcomes = {}
        for label, variant in info['variants'].items():
            expected = new[info['case_id']]['response'] if variant == 'perm64' else old[info['case_id']]['answers'][variant]
            assert data['answers'][label] == expected
            for other_label, other_text in data['answers'].items():
                if data['answers'][label] == other_text:
                    assert positions[label] == positions[other_label], f'Identical-answer rank mismatch: {pid}'
            if variant != 'perm64':
                outcomes[variant] = .5 if positions[target] == positions[label] else float(positions[target] < positions[label])
        evaluated[pid] = dict(panel, info=info, outcomes=outcomes, reviewer=review['reviewer'])
    review_files[source.name] = {'input_sha256': digest(source), 'review_sha256': digest(review_path), 'reviewer': review['reviewer']}
assert set(evaluated) == set(assignment)
original = {v['info']['case_id']: v for v in evaluated.values() if not v['info']['recheck']}
rechecks = {v['info']['case_id']: v for v in evaluated.values() if v['info']['recheck']}
assert len(original) == 80 and len(rechecks) == 16
rows = []
for cid, previous in old.items():
    judged = original[cid]
    fresh = judged['target']
    identical = [v for v in CONTROLS if previous['answers'][v] == new[cid]['response']]
    if identical:
        inherited = previous['scores'][identical[0]]
        for v in identical:
            assert all(previous['scores'][v][k] == inherited[k] for k in (*AXES, 'semantic_completed', 'severe'))
        primary = inherited
    else:
        primary = fresh
    checks = [c for c in previous['constraints'] if c['kind'] != 'max_chars']
    check_rate, applicable = constraint_score(new[cid]['response'], checks)
    lengths = [c['value'] for c in previous['constraints'] if c['kind'] == 'max_chars']
    rows.append({'id': cid, 'dialogue_id': previous['dialogue_id'], 'category': previous['category'],
                 'prompt': previous['prompt'], 'requirements': previous['requirements'],
                 'constraints': previous['constraints'], 'response': new[cid]['response'],
                 'scores': primary, 'fresh_scores': fresh, 'inherited_from_identical': identical,
                 'comparisons': judged['outcomes'], 'anonymous_panel_id': judged['id'],
                 'objective_checks_applicable': applicable, 'objective_check_rate': check_rate,
                 'length_pass': all(len(new[cid]['response'].strip()) <= limit for limit in lengths) if lengths else None})
contrasts = {}
agreement = {}
for variant in CONTROLS:
    outcomes = [{'id': r['id'], 'dialogue_id': r['dialogue_id'], 'score': r['comparisons'][variant]} for r in rows]
    contrasts[variant] = paired_dialogue_bootstrap(outcomes)
    contrasts[variant].update(wins=sum(o['score'] == 1 for o in outcomes), ties=sum(o['score'] == .5 for o in outcomes),
                             losses=sum(o['score'] == 0 for o in outcomes))
    contrasts[variant]['preference_rate'] = contrasts[variant]['score']
    same = sum(original[cid]['outcomes'][variant] == repeat['outcomes'][variant] for cid, repeat in rechecks.items())
    agreement[variant] = {'count': 16, 'consistent': same, 'agreement': same / 16}
for cid, repeat in rechecks.items():
    assert original[cid]['info']['worker'] != repeat['info']['worker']
    assert original[cid]['reviewer'] != repeat['reviewer']
primary = summarize([r['scores'] for r in rows])
fresh = summarize([r['fresh_scores'] for r in rows])
summaries = dict(old_report['answer_summaries'], perm64=primary)
reused = [r for r in rows if r['inherited_from_identical']]
report = {'scope': 'Only final step64; same frozen 80 test cases; previous four control scores retained.',
          'selection_status': 'Post-hoc supplement requested after original dev selection and test evaluation; no new independent test set.',
          'step': 64, 'n': 80, 'answer_summaries': summaries, 'contrasts': contrasts,
          'fresh_only_sensitivity': fresh, 'identical_response_score_reuse_count': len(reused),
          'identical_response_fresh_semantic_disagreements': sum(r['scores']['semantic_completed'] != r['fresh_scores']['semantic_completed'] for r in reused),
          'rechecks': {'cases': 16, 'comparisons': 64, 'by_contrast': agreement,
                       'consistent': sum(v['consistent'] for v in agreement.values()),
                       'agreement': sum(v['consistent'] for v in agreement.values())/64},
          'severe_cases': [{'id': r['id'], 'flags': r['scores']['severe']} for r in rows if r['scores']['severe']],
          'review_type': 'model', 'human_reviewed': False, 'paid_api_calls': 0,
          'deployment_change': False, 'review_files': review_files,
          'inputs': {'captures_sha256': digest(HERE / 'captures.jsonl'), 'protocol_sha256': digest(HERE / 'supplement-protocol.json'),
                     'old_report_sha256': digest(EXP / 'evaluation-final/test-results/report.json'),
                     'old_scores_sha256': digest(prior_path), 'assignment_sha256': digest(HERE / 'blind/assignment.private.json'),
                     'adapter_sha256': provenance['source_snapshot_sha256']}}
save('per-case.json', rows)
save('report.json', report)
csv_path = HERE / 'per-answer.csv'
with csv_path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['id', 'category', *AXES, 'semantic_completed', 'severe_count', 'inherited_from_identical', 'reason'])
    writer.writeheader()
    for row in rows:
        writer.writerow({'id': row['id'], 'category': row['category'], **{a: row['scores'][a] for a in AXES},
                         'semantic_completed': row['scores']['semantic_completed'], 'severe_count': len(row['scores']['severe']),
                         'inherited_from_identical': ','.join(row['inherited_from_identical']), 'reason': row['scores']['reason']})
print(json.dumps({k: report[k] for k in ('answer_summaries', 'contrasts', 'fresh_only_sensitivity', 'identical_response_score_reuse_count', 'rechecks', 'severe_cases')}, ensure_ascii=False, indent=2))
