# PERM-inspired GRPO — preparation complete

Ready to allocate GPU. See READY_FOR_GPU.json for verified source/evidence hashes.

- All209 experiment tests pass; no failures, errors or skips.
- Rewards, immutable256/32/80 reuse, native GRPO launch, same-budget initialization/calibration/selection, atomic checkpoint recovery, watchdog and four-axis evaluation implemented.
- All six cross-component review findings resolved; final-acceptance-review.md records independent source review.
- Actual local CPU calibration:0.6B20/20 and8/8;1.7B19/20 and8/8. Code fingerprints current.
- Actual local current/GRPO32/untrained-rank8 format inference passes; portable base content binding matches server.
- Server release002102 files verified, both reward models complete, actual installed native GRPO masked calculation and full recipe composition pass; torch2.6.0/vLLM0.8.5/verl0.5.0 retained.
- Server remains CPU-only2GB/.5core; no GPU activated, no training started. GPU-specific initialization/memory/target timing/first-two-updates are part of the one supervised run after user allocates hardware.
- Total20yuan includes CPU preparation; actual billing inputs still required before launch.
- Original GDPO source archive and data/old adapters preserved.
