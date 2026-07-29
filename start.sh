#!/bin/bash
# Runs both services inside the ONE container.
# If either process dies, we kill the other and exit -- so a crashed
# backend doesn't leave a zombie UI silently running (and vice versa).
set -e

(cd /app/backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload) &
BACKEND_PID=$!
echo "FastAPI started (pid $BACKEND_PID) on :8000"

(cd /app/ui && streamlit run app.py --server.address=0.0.0.0 --server.port=8501) &
UI_PID=$!
echo "Streamlit started (pid $UI_PID) on :8501"

# Wait for whichever process exits first
wait -n

echo "One process exited -- shutting down the other."
kill "$BACKEND_PID" "$UI_PID" 2>/dev/null
exit 1
