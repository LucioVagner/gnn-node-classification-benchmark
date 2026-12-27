"""Compare two directories of stored run predictions rather than compressed-file bytes."""
import argparse
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("--expected",type=int,default=50)
    args=p.parse_args()
    files=sorted(args.replay.glob("*.npz"))
    assert len(files)==args.expected, len(files)
    for path in files:
        with np.load(path,allow_pickle=False) as r,np.load(args.reference/path.name,allow_pickle=False) as a:
            assert sorted(a.files)==sorted(r.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],r[key],err_msg=path.name+":"+key)
    print(f"{len(files)} prediction/split/truth records matched exactly; 0 mismatches.")
if __name__=="__main__":
    main()
