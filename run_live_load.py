import asyncio
import json
from benchmarks.load_generator import run_load_test

async def main():
    print("Generating live traffic against http://localhost:8000 (Docker)...")
    print("Switch to your Grafana tab now!")
    
    # Send 15 requests per second for 60 seconds to the live Docker server
    res = await run_load_test(
        base_url="http://localhost:8000",
        target_rps=15.0,
        duration_seconds=60.0,
        warmup_seconds=0.0,
        concurrency=20,
        workload="mixed",
        api_key="dev-aegis-key"
    )
    
    print("\nResults:")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
