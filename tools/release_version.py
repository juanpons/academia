"""What `academia --version` prints in each image a release built (FUNCTIONAL-SPECS.md, FS-63):

    python3 tools/release_version.py <version>

Run from the repository's root by release.yaml, as a user in the group `containerd` and not as
root. `ACADEMIA_NAMESPACE`, `ACADEMIA_IMAGE` and `ACADEMIA_CUDA_IMAGE` name the images, as for the
scenarios. `ctr run <image>` mounts the image on the client's side, which only root may, so each
image is unpacked and run as the scenarios run it (test/support), one at a time, and its folder is
removed before the next. It prints one line for each image, and fails unless both print
`academia <version>` and exit 0.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "test"))
from support import containers, images  # noqa: E402


def main(version):
    want, failed = f"academia {version}", 0
    for variant in (None, "cuda"):
        try:
            img = images.image(variant)
            ran = containers.run(["academia", "--version"], variant=variant)
            if ran.status == 0 and ran.out.strip() == want:
                print(f"ok   {img.what}, {img.name}: {want}")
            else:
                print(f"FAIL {img.what}, {img.name}: {ran.said()}")
                failed += 1
        except AssertionError as e:     # Missing: no image, or none could be run
            print(f"FAIL {images.NAMED[variant]}: {e}")
            failed += 1
        finally:
            images.forget()
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
