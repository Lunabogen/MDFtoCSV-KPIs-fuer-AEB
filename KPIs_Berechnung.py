from pathlib import Path
import pandas as pd
import numpy as np
from asammdf import MDF

test


def read_mf4(mf4_path: str) -> pd.DataFrame:
    signals = ["VehSpd", "AEB_Active"]
    mdf = MDF(mf4_path)
    df = mdf.to_dataframe(channels=signals, raster=0.01, time_from_zero=True)
    df = df.reset_index().rename(columns={"index": "t"})
    return df




def simple_filter(df: pd.DataFrame):
    required = ["t", "VehSpd", "AEB_Active"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return df, 0, f"missing signals: {missing}"

    df = df.dropna(subset=["VehSpd", "AEB_Active"])
    if len(df) == 0:
        return df, 0, "empty after dropna"

    else:
        return df, 1, "ok"




def compute_kpis(df: pd.DataFrame) -> dict:
    t = df["t"].to_numpy()
    aeb = df["AEB_Active"].astype(int).to_numpy()

    # KPI1: AEB trigger time = erste steigende Flanke
    t_aeb_on = np.nan
    idx = np.where((aeb[:-1] == 0) & (aeb[1:] == 1))[0]
    if len(idx) > 0:
        t_aeb_on = float(t[idx[0]])

    # KPI2 & KPI3: simple statistics = durchschnittliche Gesch. , maximale Geschwin.
    v = df["VehSpd"].to_numpy()
    v_mean = float(np.nanmean(v))
    v_max = float(np.nanmax(v))

    return {
        "t_aeb_on_s": t_aeb_on,
        "VehSpd_mean": v_mean,
        "VehSpd_max": v_max
    }




def process_one(mf4_path: str) -> dict:
    df = read_mf4(mf4_path)
    df, valid_flag, notes = simple_filter(df)

    result = {
        "run_id": Path(mf4_path).stem,
        "file_path": mf4_path,
        "valid_flag": valid_flag,
        "notes": notes
    }

    if valid_flag == 1:
        result.update(compute_kpis(df))

    return result




def batch_to_csv(folder: str, out_csv: str):
    rows = []
    for p in Path(folder).glob("*.mf4"):
        try:
            rows.append(process_one(str(p)))
        except Exception as e:
            rows.append({
                "run_id": p.stem,
                "file_path": str(p),
                "valid_flag": 0,
                "notes": f"error: {e}"
            })

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    batch_to_csv(
        folder=r"F:\AEB\aeb_runs",
        out_csv=r"F:\AEB\aeb_kpi.csv"
    )