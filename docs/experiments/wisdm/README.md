# Controlled WISDM comparison

The CSV records the final epoch metrics printed by the five-seed verification script, rounded to four decimals. Each seed used 5,000 windows of 200 steps, four views, a 20-file limit per view, 19 subjects and 18 classes. Training used one PyTorch CPU thread, 30 pretraining epochs and 50 joint epochs.

TCN achieved the highest mean ACC (0.4148) and took 42.02 of the 47.26 training hours. MLP took 0.36 hours and LSTM took 4.88 hours.

For seed 46, forcing all native pools to one thread during the MLP replay changed the recorded ACC from 0.3734 to 0.3736. Restoring the original pool limits reproduced the saved MLP metrics. The adaptive fusion runner now restores them after computing fusion predictions and before the independent MLP replay. The LSTM replay matched under both settings. The metric tolerance remains unchanged.

Run `python docs/experiments/fusion/verify_pairs.py` from the repository root to check equal-weight fusion against LSTM across four datasets. The CSV uses logged metrics rounded to eight decimals. These checks cover arithmetic only.
