#!/bin/sh
set -eu
# Frigate's published base may contain trixie libc with bookworm source files.
# Select repositories from the installed libc ABI, without downgrading libc.
runtime_libc=$(dpkg-query -W -f='${Version}' libc6)
case "$runtime_libc" in
  2.36-*) detected_suite=bookworm ;;
  2.41-*) detected_suite=trixie ;;
  *) echo "Unsupported base libc ABI; inspect the base before selecting repositories" >&2; exit 1 ;;
esac
selected_suite=${APT_SUITE:-$detected_suite}
if [ "$selected_suite" != "$detected_suite" ]; then
  echo "APT_SUITE does not match the installed base libc ABI" >&2
  exit 1
fi
rm -f /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources
printf 'deb http://deb.debian.org/debian %s main\ndeb http://deb.debian.org/debian %s-updates main\ndeb http://security.debian.org/debian-security %s-security main\n' \
  "$selected_suite" "$selected_suite" "$selected_suite" > /etc/apt/sources.list
echo "APT sources match installed libc ABI: $selected_suite"
