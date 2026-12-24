# LIFE004 results

STOP integration and tuning: no planner advantage. Sixteen fixed test worlds passed reachability. At 512 transitions planner and hindsight Q each achieved 100% goal success and 96.875% reserved path accuracy; Brier 0. Paired success difference 0, bootstrap 95% [0,0]. A/B/A all 100%. Shuffle 28.65%, fresh and unrelated 33.33%. Reserved sequences were excluded from exploration, but their edges could be observed on other paths. No unseen-edge generalization is established.

Raw trials and summaries are in test/. Combined dev and test CPU: planner 1.484 s, Q 0.359 s, including evaluation. Peak RSS 141,901,824 B. Energy NOT_MEASURED. Timing is quantized; shared stream generation excluded. No private state or core changes. Next: require a distinct falsifiable capability before further work. Reproduce with the commands in PROTOCOL.md and summarize.py.
