"""BTC-only 4h range report (research shadow product).

Isolated from the live coin pipeline: nothing under scripts/fetch_and_rank.py
imports this package, so a failure here cannot stop coin recommendations or the
frozen pilot. Data comes straight from public exchange APIs into its own
SQLite file (output/btc/market.sqlite), never from the shared price DB whose
anchor-hour bars are stored half-formed.
"""
