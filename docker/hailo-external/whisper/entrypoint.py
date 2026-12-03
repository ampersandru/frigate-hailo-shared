"""Serve HTTP by default and retain the explicit --audio file-test CLI."""

import sys

if len(sys.argv) == 1 or sys.argv[1] == "serve":
    from server import main
else:
    from transcribe import main

main()
