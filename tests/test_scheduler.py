from apscheduler.triggers.cron import CronTrigger

from squeeze_hunter.scheduler import build_scheduler, list_job_specs


def test_scheduler_has_expected_jobs() -> None:
    specs = list_job_specs()
    job_ids = {s["id"] for s in specs}
    assert {
        "ingest_eod",
        "nightly_scan",
        "premarket_data",
        "premarket_verify",
        "intraday_loop",
        "moc_decision",
        "eod_close",
        "social_ingest",
        "agent_run",
        "social_premarket",
        "agent_recheck",
    }.issubset(job_ids)


def test_intraday_uses_60s_interval() -> None:
    specs = {s["id"]: s for s in list_job_specs()}
    assert specs["intraday_loop"]["trigger"] == "interval"
    assert specs["intraday_loop"]["seconds"] == 60


def test_build_scheduler_registers_all_jobs() -> None:
    sched = build_scheduler(
        callbacks={
            "ingest_eod": lambda: None,
            "nightly_scan": lambda: None,
            "premarket_data": lambda: None,
            "premarket_verify": lambda: None,
            "intraday_loop": lambda: None,
            "moc_decision": lambda: None,
            "eod_close": lambda: None,
            "social_ingest": lambda: None,
        }
    )
    job_ids = {j.id for j in sched.get_jobs()}
    assert {"ingest_eod", "nightly_scan", "intraday_loop", "social_ingest"}.issubset(job_ids)


def test_cron_specs_carry_day_of_week() -> None:
    specs = {s["id"]: s for s in list_job_specs()}
    assert {k: specs["social_ingest"][k] for k in ("hour", "minute", "day_of_week")} == {
        "hour": 17,
        "minute": 30,
        "day_of_week": "mon-sun",
    }
    assert [
        (specs[j]["hour"], specs[j]["minute"])
        for j in ("agent_run", "social_premarket", "agent_recheck")
    ] == [(18, 0), (7, 30), (7, 45)]
    for jid in (
        "ingest_eod",
        "nightly_scan",
        "premarket_data",
        "premarket_verify",
        "moc_decision",
        "eod_close",
        "agent_run",
        "social_premarket",
        "agent_recheck",
    ):
        assert specs[jid]["day_of_week"] == "mon-fri", jid
    assert all(s["tz"] == "America/New_York" for s in specs.values() if s["trigger"] == "cron")


def test_build_scheduler_applies_each_spec_day_of_week() -> None:
    sched = build_scheduler({s["id"]: (lambda: None) for s in list_job_specs()})
    dow = {
        j.id: {f.name: str(f) for f in j.trigger.fields}["day_of_week"]
        for j in sched.get_jobs()
        if isinstance(j.trigger, CronTrigger)
    }
    assert dow["social_ingest"] == "mon-sun"
    assert dow["eod_close"] == "mon-fri"
    assert dow["agent_run"] == "mon-fri"
