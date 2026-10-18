# Fetch the Sen1Floods11 AOT, cloud mask and sun angle on your computer

The build container cannot reach AWS, so this step runs on your machine. It reads ESA's
Sentinel-2 Collection-1 L2A from the public AWS mirror (Earth Search). No account is needed.
It downloads only the chip windows, about 1 GB of Sen1Floods11 plus a few MB of L2A.

```bash
# 1. Get the code folder from the project (grss/code) and open a terminal in it
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-data.lock
export PYTHONPATH=src                                   # Windows: set PYTHONPATH=src

# 2. Sen1Floods11 chips (the L2A fetch needs their footprints)
python -m data.cli download --dataset sen1floods11

# 3. The L2A layers for every chip
python -m data.cli fetch-l2a --dataset sen1floods11

# 4. Zip the result and upload it to the project thread
#    (raw/sen1floods11/l2a plus data/sen1floods11/l2a_fetch_status.json)
```

If step 3 reports chips with `no_collection1_l2a`, run it again with `--window-days 1`.
