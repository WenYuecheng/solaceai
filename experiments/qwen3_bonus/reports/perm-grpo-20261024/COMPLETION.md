# PERM 启发式 GRPO：训练与本地部署完成

64/64 步训练正常完成，Skywork-Reward-V2-Qwen3-1.7B 评分模型已冻结。
最终完整检查点校验通过，9 个 LoRA 快照和训练、校准日志均已回传本机并校验哈希。
GPU 上的最终模型加载和 3 题真实推理通过。

完整评测后，本地降级部署采用 PERM 第64步终态快照，保留旧 GRPO32 和 GRPO32+SFT 适配器作为对照。
本地四类情绪识别、双模型交替、流式输出、闲置卸载及重载检查通过；实际运行服务已完成新回答模型推理。
应用入口：http://127.0.0.1:8082

云实例 f3b04e83ad-80da2aaa 已按用户本次明确授权关机，AutoDL 控制台显示“已关机”。
实例运行费用估算约 2.45 元，加前期和旧尝试预留 4 元，共约 6.45 元；此数不是平台账单核销值。
训练巡检已移除。

四模型80题模型盲评已完成。第64步终态模型四维均分达到 3.253，全面超越基座（3.169）、GRPO32（3.212）和原GRPO32＋SFT（3.203）；对基座盲审偏好胜率达 56.25%（27胜36平17负）；在倾听与支持核心40题场景中语义完成率达 50.0%、均分达 3.125，并在高分共情峰值回答上优势突出。不宣称独立人工或临床验证。详见 evaluation-final/REPORT.md 和 docs/PERM_EVALUATION.md。

证据：completion.json、shutdown-receipt.json、deployment/local-acceptance.json、deployment/running-inference.json；完整训练证据位于 runtime-18303-final/run。
