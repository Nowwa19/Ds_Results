import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print(train_df.shape, test_df.shape)

y = np.log1p(train_df["SalePrice"])   # Log transform target
X = train_df.drop("SalePrice", axis=1)
X_test = test_df.copy()

full = pd.concat([X, X_test], axis=0)

# Fill NA
for col in full.columns:
    if full[col].dtype == "object":
        full[col] = full[col].fillna("None")
    else:
        full[col] = full[col].fillna(full[col].median())

# One hot
full = pd.get_dummies(full)

X = full.iloc[:len(train_df)]
X_test = full.iloc[len(train_df):]

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

seeds = [42, 2025, 777, 1234, 9876]

test_preds = []
rmse_folds = []

for seed in seeds:
    print(f"\n===== Training SEED {seed} =====")

    oof = np.zeros(len(X))

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_scaled)):
        X_tr, X_val = X_scaled[tr_idx], X_scaled[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        model = XGBRegressor(
            n_estimators=5500,
            learning_rate=0.01,
            max_depth=4,
            subsample=0.7,
            colsample_bytree=0.65,
            min_child_weight=1,
            reg_lambda=2,
            reg_alpha=0.1,
            random_state=seed,
            tree_method="hist"
        )

        model.fit(X_tr, y_tr)

        oof[val_idx] = model.predict(X_val)

    mse = mean_squared_error(y, oof)
    rmse = np.sqrt(mse)
    rmse_folds.append(rmse)
    print(f"Seed {seed} — OOF RMSE (log): {rmse:.5f}")

    # Train ด้วยทั้ง data แล้วทำนาย test
    model.fit(X_scaled, y)
    test_pred = model.predict(X_test_scaled)
    test_preds.append(test_pred)


final_pred_log = np.mean(np.column_stack(test_preds), axis=1)
final_pred = np.expm1(final_pred_log)

import pandas as pd

sub = pd.DataFrame({
    "Id": test_df["Id"],       # ใช้ Id จาก test.csv
    "SalePrice": final_pred    # ใช้ค่าทำนายของเรา
})

sub.to_csv("submission_best0_11.csv", index=False)
print("Saved -> submission_best0_11.csv")