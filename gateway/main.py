import os, sys, uvicorn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    uvicorn.run("gateway.app:app", host="0.0.0.0",
                port=int(os.environ.get("AEGIS_PORT", "8000")),
                log_level="warning")
