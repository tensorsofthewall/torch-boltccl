"""`python -m torch_boltccl.info`: print what is installed (package, torch, libboltccl runtime, C ABI, wire protocol, devices)."""
import json
import sys

import torch_boltccl


def main() -> int:
    data = torch_boltccl.info()
    if "--json" in sys.argv[1:]:
        print(json.dumps(data, indent=1))
    else:
        for k, v in data.items():
            print(f"{k:18} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
