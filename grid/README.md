# Grid stress signal for the controller demo

`ercot_hbhubavg_20260128_event.csv` — ERCOT real-time LMP at HB_HUBAVG, 5-minute
intervals, 28 Jan 2026 11:40–14:40 UTC (05:40–08:40 Central, winter morning peak).
Peak $1,350.50/MWh at 13:10 UTC — the highest 5-minute price in Jan–Aug 2026 of
the ercot-rtcb-bench dataset (Karthik's benchmark, ERCOT public SCED data via gridstatus).
Extracted 30 Nov 2026 from `ercot-rtcb-bench/data/processed/forecaster/rt_prices/`.

The controller compresses time (default 1 interval = 15 s, so the 3-hour event
plays in ~9 minutes) and maps price to a requested power cut. The mapping is a
modelling choice, stated in the controller, not a market rule.
