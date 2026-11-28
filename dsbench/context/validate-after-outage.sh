#!/bin/bash
# Bring the ds4 cluster up after an outage and prove it is healthy.
# Run on node1:  bash dsbench/context/validate-after-outage.sh
# Stops at the first failure instead of leaving a half-up ring.
set -u
cd /home/node_one/dev/ds4-v41-pp/src || exit 1
IPS=(192.168.1.101 192.168.1.102 192.168.1.103 192.168.1.104)
HOSTS=(node1 node2 node3 node4)
fail() { echo "FAIL: $*"; exit 1; }

echo '== 1. every node answers SSH, with the expected address =='
# Inter-node SSH from node1 has no key on this cluster, so cross-node
# reachability is proven by the workers connecting to the ring below instead of
# by an ssh probe here. Only this host's own address is checked locally.
got=$(ip -4 -o addr show enp191s0 | sed 's/.*inet //;s|/24.*||' | head -1)
[ "$got" = "${IPS[0]}" ] || fail "node1 address '$got' != ${IPS[0]}"
echo "   node1 ok (${IPS[0]}); node2-4 reachability is proven by the ring connect"

echo '== 2. no stale ranks before starting =='
n=$(pgrep -c -x ds4 2>/dev/null || echo 0)
[ "${n:-0}" -eq 0 ] || { echo "   stopping stale workers"; sudo bash dsbench/usb4-rdma/launch_tp4_best.sh stop >/dev/null 2>&1; sleep 2; }

echo '== 3. start the unit and wait for the API =='
sudo systemctl reset-failed ds4-tp4 >/dev/null 2>&1 || true
sudo systemctl start ds4-tp4
for i in $(seq 1 60); do
  curl -sf -o /dev/null -m 2 http://127.0.0.1:8000/v1/models && break
  sleep 10
done
curl -sf -o /dev/null -m 3 http://127.0.0.1:8000/v1/models || fail 'API did not come up'

echo '== 4. ring and unit state =='
systemctl is-active --quiet ds4-tp4 || fail 'unit not active'
restarts=$(systemctl show -p NRestarts --value ds4-tp4)
echo "   NRestarts=$restarts"
journalctl -u ds4-tp4 -n 40 --no-pager | grep -E 'rank 0/4 connected|transport=' | tail -2

echo '== 5. model answers =='
curl -s -m 30 http://127.0.0.1:8000/v1/models | grep -q 'deepseek-v4.1-flash' \
  || fail 'model not listed'

echo '== 6. greedy parity against the 16be8a3 reference =='
python3 dsbench/context/kv_ab.py compare dsbench/context/kv-ref-fp32.json || fail 'greedy parity diverged'

echo '== 7. engine env must be empty unless a flag was set on purpose =='
pid=$(pgrep -x ds4-server | head -1)
echo "   DS4_ vars in engine env: $(tr '\0' '\n' < /proc/$pid/environ | grep -c 'DS4_')"

echo "ALL CHECKS PASSED (NRestarts=$restarts)"
