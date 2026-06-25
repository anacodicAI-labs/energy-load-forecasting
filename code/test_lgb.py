import numpy as np
import pandas as pd
import lightgbm as lgb

n = 200
df = pd.DataFrame(
    {
        "load_lag_24": np.random.rand(n),
        "hour": 0,
        "is_holiday": False,
        "load_mw": np.random.rand(n) * 1000 + 10000,
    }
)

X = df[["load_lag_24", "hour", "is_holiday"]]
y = df["load_mw"]

print("Fitting LGBM...")
model = lgb.LGBMRegressor()
model.fit(X, y)
print("Success!")
