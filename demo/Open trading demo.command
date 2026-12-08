#!/bin/bash
# Double-click to open the trading demo in Chrome (falls back to the default browser).
cd "$(dirname "$0")"
open -a "Google Chrome" trading.html 2>/dev/null || open -a Safari trading.html
