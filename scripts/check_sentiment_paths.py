"""Independently verify saved paths and audit additional five-day matching."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.dataset import sha256
from emo_agent.state_paths import METRICS, aggregate, matching_table

ROOT = Path(__file__).resolve().parents[1]


def main(run_id):
    out = ROOT/"outputs"/run_id
    prior = ROOT/"outputs/sentiment_state_20d_v1"
    run = json.loads((out/"run.json").read_text(encoding="utf8"))
    for base, files in [(ROOT,run["inputs"]),(out,run["artifacts"])]:
        for file,digest in files.items():
            if sha256(base/file)!=digest:
                raise ValueError(f"Snapshot hash changed: {file}")
    config = json.loads((ROOT/"configs/sentiment_path_v1.json").read_text(encoding="utf8"))
    counts = {}
    for name in ["company","industry"]:
        paths = pd.read_csv(out/f"{name}_complete_paths.csv",dtype={"code":str,"sector":str})
        panel = pd.read_csv(prior/f"{name}_panel.csv",dtype={"code":str,"sector":str},
                            usecols=["date","code","sector","target","asset_forward"])
        linked = paths.merge(panel,on=["date","code","sector"],validate="one_to_one")
        assert len(linked)==len(paths)
        np.testing.assert_allclose(paths[["raw_0","relative_0"]],0,atol=1e-12)
        np.testing.assert_allclose(linked.relative_20,linked.target,rtol=0,atol=1e-10)
        np.testing.assert_allclose(linked.raw_20,linked.asset_forward,rtol=0,atol=1e-10)
        np.testing.assert_allclose(paths.early,paths.relative_5,rtol=0,atol=1e-12)
        prices = 1+paths[[f"raw_{d}" for d in range(21)]].to_numpy()
        drawdown = (1-prices/np.maximum.accumulate(prices,axis=1)).max(axis=1)
        np.testing.assert_allclose(drawdown,paths.max_drawdown,rtol=0,atol=1e-12)
        counts[name] = len(paths)
        if name=="company":
            # Diagnostic chosen after visual inspection. Match the recent five-day
            # relative return as well as the original twenty-day trend stratum.
            inverse_raw = 1+paths["raw_-5"]
            inverse_benchmark = inverse_raw-paths["relative_-5"]
            paths["pre5"] = pd.cut(1/inverse_raw-1/inverse_benchmark,[-np.inf,-.01,0,.01,np.inf],labels=False)
            date_clock = pd.read_csv(out/f"{name}_coverage.csv",usecols=["fold","date"])
            with threadpool_limits(limits=2):
                subset,daily,strata,arms = matching_table(paths,"heat",True,METRICS,extra_strata=["pre5"])
                result = aggregate(daily,strata,arms,date_clock,config,True,METRICS)
            result.to_csv(out/"company_heat_pre5_diagnostic.csv",index=False)
            counts["pre5_diagnostic"] = {"rows":len(subset),"dates":subset.date.nunique(),
                                           "by_arm":subset.arm.value_counts().to_dict()}
    (out/"independent_verification.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf8")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="sentiment_path_v1")
    main(parser.parse_args().run_id)
