#!/bin/bash
# Launch parallel benchmarks with LLM_API_KEY properly set
set -e

cd /workspace/poker-bot

# Source the Hermes env file which has ZAI_API_KEY/GLM_API_KEY
if [ -f /home/ubuntu/.hermes/.env ]; then
    # Export variables (skip comments and empty lines)
    while IFS='=' read -r key value; do
        # Skip comments and empty lines
        [[ "$key" =~ ^#.*$ ]] && continue
        [[ -z "$key" ]] && continue
        # Remove surrounding quotes from value
        value="${value%\"}"
        value="${value#\"}"
        export "$key"="$value"
    done < /home/ubuntu/.hermes/.env
fi

# Map ZAI_API_KEY to LLM_API_KEY if not already set
if [ -z "$LLM_API_KEY" ] && [ -n "$ZAI_API_KEY" ]; then
    export LLM_API_KEY="$ZAI_API_KEY"
fi

if [ -z "$GLM_API_KEY" ] && [ -n "$ZAI_API_KEY" ]; then
    export GLM_API_KEY="$ZAI_API_KEY"
fi

echo "=== Environment Check ==="
echo "LLM_API_KEY set: ${LLM_API_KEY:+YES (${LLM_API_KEY:0:8}...)}"
echo "ZAI_API_KEY set: ${ZAI_API_KEY:+YES (${ZAI_API_KEY:0:8}...)}"
echo "=========================="

exec python3 scripts/iter_parallel.py --lanes 3 --mode llm "$@"
