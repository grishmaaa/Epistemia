#!/usr/bin/env bash
# =============================================================================
# AutoResearch Agent — End-to-End Smoke Test
# =============================================================================
# Prerequisites:
#   - docker-compose up -d (all services running)
#   - .env configured with valid LLM_API_KEY
#
# Usage:
#   ./scripts/test_e2e.sh
# =============================================================================

set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8200}"
TOPIC="${1:-Recent advances in efficient attention mechanisms}"
MAX_WAIT=300  # 5 minutes

echo "=========================================="
echo " AutoResearch Agent — E2E Smoke Test"
echo "=========================================="

# 1. Health check
echo "[1/4] Checking health..."
HEALTH=$(curl -sf "${BASE_URL}/health" 2>/dev/null || echo "FAILED")
if echo "$HEALTH" | grep -q '"status":"ok"'; then
    echo "  ✅ Health check passed"
else
    echo "  ❌ Health check failed: $HEALTH"
    exit 1
fi

# 2. Metrics endpoint
echo "[2/4] Checking metrics..."
METRICS=$(curl -sf "${BASE_URL}/metrics" 2>/dev/null || echo "FAILED")
if echo "$METRICS" | grep -q "llm_api_request_total"; then
    echo "  ✅ Metrics endpoint responding"
else
    echo "  ❌ Metrics endpoint failed"
    exit 1
fi

# 3. Submit research request
echo "[3/4] Submitting research topic: '${TOPIC}'"
RESPONSE=$(curl -sf -X POST "${BASE_URL}/research" \
    -H 'Content-Type: application/json' \
    -d "{\"topic\": \"${TOPIC}\"}" \
    --max-time "${MAX_WAIT}" 2>/dev/null || echo "FAILED")

if echo "$RESPONSE" | grep -q '"report"'; then
    echo "  ✅ Research report received"
else
    echo "  ❌ Research request failed: ${RESPONSE:0:200}"
    exit 1
fi

# 4. Validate report structure
echo "[4/4] Validating report structure..."
REPORT=$(echo "$RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin)['report'])" 2>/dev/null || echo "")
WORD_COUNT=$(echo "$REPORT" | wc -w)
HAS_CITATIONS=$(echo "$REPORT" | grep -c '\[' || true)

if [ "$WORD_COUNT" -ge 200 ]; then
    echo "  ✅ Word count: ${WORD_COUNT} (≥200)"
else
    echo "  ⚠️  Word count: ${WORD_COUNT} (<200)"
fi

if [ "$HAS_CITATIONS" -ge 1 ]; then
    echo "  ✅ Citations found: ${HAS_CITATIONS} references"
else
    echo "  ⚠️  No citations found in report"
fi

echo ""
echo "=========================================="
echo " E2E Smoke Test Complete"
echo "=========================================="
