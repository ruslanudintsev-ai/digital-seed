# DS-RANK-SNR-DIAGNOSTIC — results

Completed 240 lives on eight paired DEV seeds. No heldout or tuning. See endpoints.jsonl for each world’s endpoints, return, drops, sustained95 and censoring, summary.json for paired contrasts and raw evidence SHA-256, and the four method JSONL files for checkpoint history and powers.

At birth rank 3, NN rank3 minus rank6 worst-endpoint accuracy averaged −4.00 pp. Matching signal, nuisance and both changed rank3 NN by +1.46, +0.05 and +1.51 pp. None met the preregistered 5 pp threshold. At birth rank 6 the original rank3 NN deficit was −35.50 pp. Ridge on that representation reduced the rank gap to −14.55 pp. The privileged rank3 oracle NN improved over learned rank3 NN by 10.30 pp in 8/8 worlds, and by 8.79 pp in 8/8 with joint energy matching.

These observations support a representation or denoising limitation in this generator. The oracle supplies both true dimension and nuisance removal, so the cause is not uniquely identified. Energy matching does not remove geometry differences. The paired generator preserves the night sensor law but uses new paired random draws. Results do not establish a general learning advantage.

Worker CPU maxima NN/ridge/oracle NN/oracle ridge were 46.86/38.48/21.98/16.83 s. Peak sampled RSS was below 50 MB per worker. Energy NOT_MEASURED. Source blob verification PASS before execution. Independent POPPER review pending. No core integration. Stop and review the evidence before deciding on a new experiment.

Reproduce in a clean checkout with python experiments/DS-RANK-SNR-DIAGNOSTIC/run.py --verify, then --run and python experiments/DS-RANK-SNR-DIAGNOSTIC/analyze.py. Existing raw outputs are protected against overwrite.
