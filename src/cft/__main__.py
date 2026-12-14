import sys

if len(sys.argv) > 1 and sys.argv[1] == "diagnose":
    from .diagnose import main

    sys.exit(main(sys.argv[2:]))
if len(sys.argv) > 1 and sys.argv[1] == "locate":
    from .locate import main

    sys.exit(main(sys.argv[2:]))
if len(sys.argv) > 1 and sys.argv[1] == "audit":
    from .audit import main

    sys.exit(main(sys.argv[2:]))
print("usage: python -m cft diagnose|locate|audit --help", file=sys.stderr)
sys.exit(2)
