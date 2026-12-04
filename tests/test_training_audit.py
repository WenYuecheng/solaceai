"""
SolaceAI 模型微调产物与训练数据审计测试 (Training Artifacts & Data Audit Tests)

本测试模块验证微调数据集与训练源码打包的免执行静态审计机制：
1. 压缩包内样本流式规范化去重 (`test_audit_detects_near_duplicate_user_input_without_extracting`):
   - 验证在无需解压到磁盘的前提下，流式读取 zip 归档中的 jsonl 样本，识别去除标点符号后的用户输入重复样本（Normalized Duplicates）。
   - 验证审计报告中真实记录标签分布，同时明确声明 `lossMaskVerified=False`，防止误判。
2. 训练源码静态 AST 参数提取与局限性声明 (`test_training_source_config_is_not_runtime_mask_proof`):
   - 验证通过 AST 语法树安全解析归档中的 `train.py`，提取 SFTConfig 中的 `completion_only_loss` 和验证集切分比例（test_size=0.1）。
   - 验证静态配置与运行时实际张量掩码生效之间的局限性边界说明。
"""

from __future__ import annotations

import io
import json
import tarfile
import zipfile

from evaluation.suites.training_audit import audit_archive, audit_training_bundle


def test_audit_detects_near_duplicate_user_input_without_extracting(tmp_path) -> None:
    """验证无需解压缩即可流式检测训练集中的标点规整化重复用户输入"""
    path = tmp_path / 'data.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(
            'samples.jsonl',
            '\n'.join(json.dumps({'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': '焦虑'}]}) for text in ['考试紧张！', '考试紧张']),
        )
    report = audit_archive(path)
    assert report['records'] == 2
    assert report['normalizedDuplicateUserInputs'] == 1
    assert report['labels'] == {'焦虑': 2}
    assert report['lossMaskVerified'] is False


def test_training_source_config_is_not_runtime_mask_proof(tmp_path) -> None:
    """验证基于 AST 静态检测训练源码中的 SFT 损失掩码与切分比例配置"""
    path = tmp_path / 'training.tar.gz'
    code = b'args=SFTConfig(completion_only_loss=True,packing=False)\nsplit=dataset.train_test_split(test_size=0.1,shuffle=True)\n'
    with tarfile.open(path, 'w:gz') as archive:
        info = tarfile.TarInfo('train.py')
        info.size = len(code)
        archive.addfile(info, io.BytesIO(code))
    report = audit_training_bundle(path)
    assert report['completionOnlyLossConfigured'] is True
    assert report['validationFractionConfigured'] == 0.1
    assert report['runtimeMaskVerified'] is False
