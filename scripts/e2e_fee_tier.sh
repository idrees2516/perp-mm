#!/bin/bash
# One-shot E2E: start dev server fresh, verify Performance tab fee-tier UI,
# screenshot, regression-check tabs. All in one call so the sandbox cannot
# reap the server mid-flow.
set -u
cd /home/z/my-project
pkill -f "next dev" 2>/dev/null; pkill -f "next-server" 2>/dev/null; sleep 2
rm -rf .next
(setsid nohup bun run dev </dev/null >/dev/null 2>&1 &)
# wait for ready
for i in $(seq 1 40); do
  sleep 3
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 http://localhost:3000/ 2>/dev/null)
  [ "$code" = "200" ] && { echo "SERVER_UP after $((i*3))s"; break; }
done
[ "$code" = "200" ] || { echo "SERVER_FAILED"; exit 1; }
# warm the analytics endpoint (first compile is slow)
curl -s -o /dev/null -w "analytics:%{http_code} " --max-time 150 http://localhost:3000/api/analytics
curl -s -o /dev/null -w "tape:%{http_code}\n" --max-time 150 http://localhost:3000/api/tape

agent-browser open http://localhost:3000/ >/dev/null 2>&1
agent-browser wait --load networkidle >/dev/null 2>&1
sleep 3
# switch to Performance tab (retry snapshot ref)
REF=$(agent-browser snapshot -i 2>/dev/null | rg 'tab "Performance"' | rg -o 'ref=e[0-9]+' | head -1 | cut -d= -f2)
[ -n "$REF" ] && agent-browser click @"$REF" >/dev/null 2>&1
sleep 10
CHECK=$(agent-browser eval "const q=document.body.innerText; JSON.stringify({len:q.length, tier_matrix:q.includes('whole book per fee tier'), tier_chips:q.includes('fee tier:'), tighten_pnl:q.includes('tighten wins (PnL)'), tier_profit:q.includes('tier to profit'), be_col:q.includes('b.e. fee @0.75σ'), rebate_chip:q.includes('reb 0.50'), sweep_at:q.includes('the full sweep at'), pairs_sec:q.includes('profitability')||q.includes('live-pairs')})" 2>/dev/null | tail -1)
echo "PERF_CHECKS: $CHECK"
# screenshot the ladder/tier area (full page)
agent-browser set viewport 1600 1000 >/dev/null 2>&1
agent-browser screenshot --full /home/z/my-project/download/ui_fee_tier_matrix.png >/dev/null 2>&1
echo "SHOT1:$?"
# regression: two other tabs render
for TAB in "Live Exchanges" "RL Tuner"; do
  R=$(agent-browser snapshot -i 2>/dev/null | rg "tab \"$TAB\"" | rg -o 'ref=e[0-9]+' | head -1 | cut -d= -f2)
  [ -n "$R" ] && agent-browser click @"$R" >/dev/null 2>&1
  sleep 3
  L=$(agent-browser eval "document.body.innerText.length" 2>/dev/null | tail -1)
  echo "TAB[$TAB] textlen=$L"
done
agent-browser screenshot --full /home/z/my-project/download/ui_regression_tabs.png >/dev/null 2>&1
echo "SHOT2:$?"
agent-browser errors 2>/dev/null | tail -3
echo "DONE"
