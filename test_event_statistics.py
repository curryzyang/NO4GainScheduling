from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from common import SCHEMA,save_csv,save_json
from event_statistics import (case_intervals,write_interval_statistics,summarize,
                              write_compact_interval_statistics,load_compact_interval_statistics)
from run_experiments import initial_condition_bank


def fixture(method,trial,times,end=1.,status="complete"):
    meta = dict(metadata=dict(method=method,trial=trial,initial_seed=10+trial,time_scale=1.),
                summary=dict(observed_final_time=end,status=status,online_applications=len(times)))
    events = [dict(kind="provider_initialization",applied_time=0.)]+[
        dict(kind="online_update",applied_time=t) for t in times]
    return meta,events


class IntervalStatisticsTests(unittest.TestCase):
    def test_first_interval_and_terminal_censoring(self):
        meta,events = fixture("A",0,[.2,.5])
        rows,trial = case_intervals(meta,events,"A0")
        np.testing.assert_allclose([r["interval_seconds"] for r in rows],[.2,.3])
        self.assertEqual(trial["terminal_tail_seconds"],.5)
        self.assertTrue(trial["terminal_tail_right_censored"])
        self.assertEqual(trial["completed_intervals"],2)

    def test_zero_update_trial_is_retained(self):
        meta,events = fixture("A",1,[])
        rows,trial = case_intervals(meta,events,"A1")
        self.assertEqual(rows,[])
        self.assertTrue(trial["no_online_updates"])
        self.assertEqual(trial["terminal_tail_seconds"],1.)
        self.assertIsNone(trial["mean_interval_seconds"])

    def test_pooling_common_bins_missing_partial_and_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_json(root/"experiment.json",dict(schema=SCHEMA,arguments=dict(trials=2,time_scales=[1.],
                horizon=1.,monitor_period=.01),expected_methods=["A","B","C","open_loop"]))
            for method,trial,times,end,status in [
                ("A",0,[.2,.5],1.,"complete"),("A",1,[],1.,"complete"),
                ("B",0,[.1,.4,.9],1.,"complete"),("B",1,[.25],.35,"diverged")]:
                path = root/f"{method}_{trial}";path.mkdir()
                meta,events = fixture(method,trial,times,end,status)
                save_json(path/"result.json",meta);save_csv(path/"events.csv",events)
            result = write_interval_statistics(root,bins=6)
            summary = {r["method"]:r for r in result["summary"]}
            self.assertEqual(len(result["intervals"]),6)
            self.assertAlmostEqual(summary["A"]["mean_seconds"],.25)
            self.assertEqual(summary["A"]["trials_without_updates"],1)
            self.assertEqual(summary["B"]["partial_trials"],1)
            self.assertAlmostEqual(summary["B"]["mean_seconds"],.2875)
            self.assertEqual(summary["C"]["missing_trials"],2)
            self.assertIsNone(summary["C"]["mean_seconds"])
            edges = {}
            for method in ["A","B","C"]:
                rows = [r for r in result["histogram"] if r["method"]==method]
                edges[method] = [(r["left_seconds"],r["right_seconds"]) for r in rows]
                density_integral = sum(r["probability_density_per_second"]*
                                       (r["right_seconds"]-r["left_seconds"]) for r in rows)
                self.assertAlmostEqual(density_integral,1. if method!="C" else 0.)
            self.assertEqual(edges["A"],edges["B"])
            self.assertEqual(edges["A"],edges["C"])
            for method in ["A","B"]:
                rows = [r for r in result["ecdf"] if r["method"]==method]
                self.assertEqual(rows[-1]["cumulative_probability"],1.)
            self.assertEqual(len(list(root.glob("inter_event_*.csv"))),5)
            self.assertTrue(json.loads((root/"inter_event_statistics.json").read_text())["policy"])

    def test_invalid_events_and_duplicate_trials_are_rejected(self):
        for times in [[.2,.2],[.3,.2],[1.1],[0.]]:
            meta,events = fixture("A",0,times)
            with self.assertRaises(ValueError):
                case_intervals(meta,events,"invalid")
        meta,events = fixture("A",0,[.2])
        rows,trial = case_intervals(meta,events,"duplicate")
        with self.assertRaises(ValueError):
            summarize(rows,[trial,trial],2)

    def test_compact_density_export_without_case_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_json(root/"experiment.json",dict(schema=SCHEMA,
                arguments=dict(experiment="initial-conditions",trials=2,time_scales=[1.],horizon=1.,monitor_period=.01),
                expected_methods=["A","B","C"],result_storage=dict(mode="interval_statistics_only")))
            intervals,trials = [],[]
            for method,trial,times,end,status in [
                ("A",0,[.2,.5],1.,"complete"),("A",1,[],1.,"complete"),
                ("B",0,[.1,.4,.9],1.,"complete"),("B",1,[.25],.35,"diverged")]:
                meta,events = fixture(method,trial,times,end,status)
                rows,record = case_intervals(meta,events,f"{method}_{trial}")
                intervals.extend(rows);trials.append(record)
            compact = write_compact_interval_statistics(root,intervals,trials,bins=6)
            full = summarize(intervals,trials,2,["A","B","C"],[1.],6,.01,1.)
            self.assertEqual(compact["summary"],full[0])
            self.assertEqual(compact["interval_count"],6)
            for method in ["A","B","C"]:
                self.assertTrue((root/f"inter_event_probability_{method}.csv").is_file())
                rows = [r for r in compact["histogram"] if r["method"]==method]
                area = sum(r["bin_width_seconds"]*r["probability_density_per_second"] for r in rows)
                self.assertAlmostEqual(area,0. if method=="C" else 1.)
            self.assertFalse(list(root.glob("*/trajectory*")))
            self.assertFalse((root/"inter_event_intervals.csv").exists())
            self.assertFalse((root/"inter_event_ecdf.csv").exists())
            loaded = load_compact_interval_statistics(root)
            self.assertEqual(loaded["histogram"],compact["histogram"])
            self.assertEqual(write_interval_statistics(root,bins=6)["summary"],full[0])
            with self.assertRaises(ValueError):
                load_compact_interval_statistics(root,bins=8)

    def test_300_distinct_reproducible_spatial_initial_conditions(self):
        a,rows = initial_condition_bank(40,300,1234)
        b,again = initial_condition_bank(40,300,1234)
        self.assertEqual(a.shape,(300,80))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(rows,again)
        self.assertEqual([r["initial_seed"] for r in rows],list(range(1234,1534)))
        self.assertEqual(len({r["initial_sha256"] for r in rows}),300)
        # Changes spatial shapes, rather than scaling one initial function.
        normalized = a/np.linalg.norm(a,axis=1)[:,None]
        self.assertEqual(len(np.unique(np.round(normalized,10),axis=0)),300)


if __name__=="__main__":
    unittest.main()
