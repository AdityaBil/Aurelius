"""Deprecated legacy training entrypoint retained as a thin shim to `train.py`."""

from train import main

if __name__ == "__main__":
    print("[INFO] `clone_file_v2.py` is deprecated; delegating to `train.py`...")
    main()
