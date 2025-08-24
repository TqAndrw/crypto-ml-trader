import pandas as pd
dfh = pd.read_parquet("data/features/BTCUSDT_1h_labeled.parquet")
dfd = pd.read_parquet("data/features/BTCUSDT_1d_labeled.parquet")
print("1h class counts:\n", dfh["y_cls"].value_counts(normalize=True).sort_index())
print("1d class counts:\n", dfd["y_cls"].value_counts(normalize=True).sort_index())
