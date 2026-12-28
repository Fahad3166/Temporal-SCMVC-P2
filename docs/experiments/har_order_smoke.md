# HAR integration check on 1,000 windows

At 715f267 the four models ran on the UCI HAR training partition in a separate Linux CPU environment (Python 3.12, PyTorch 2.16.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0). I called the runner's run function with one reconstruction epoch and one joint epoch for this check. The Mac pilot uses 10 and 15. Exclude these scores from pilot and baseline aggregates.

Seed 42 covered 21 subjects. The sampled indices matched the seeded draw. The 640 fit and 360 scoring positions partitioned the draw. All four models completed 15 updates per phase without skips. The four saved histories, nonempty checkpoint files and score rows passed consistency checks.

The probes took 85.7 seconds. Both gains for total acceleration were negative. The larger gain selected LSTM. Body acceleration selected TCN and the gyroscope selected LSTM. The mixed model trailed the fixed models in ACC in this short run. One epoch per phase cannot answer whether routing helps over the scheduled training budget.

```csv
seed,model,routes,parameters,seconds,epoch,acc,nmi,ari,pur
42,mlp,mlp/mlp/mlp,9495192,4.811250072000007,1,0.569,0.5121626010486758,0.4151361101021093,0.579
42,tcn,tcn/tcn/tcn,8789568,136.55972899899996,1,0.57,0.606364244773317,0.4611303106167193,0.638
42,lstm,lstm/lstm/lstm,5699712,28.487468971999988,1,0.62,0.6002851362298272,0.4909890046590215,0.682
42,routed,lstm/tcn/lstm,6729664,69.33358210800009,1,0.561,0.5587977698056125,0.43830344154392875,0.617
```
