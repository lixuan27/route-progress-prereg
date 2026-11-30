#!/bin/bash
# rl/rp_stage_env.sh -- copy the project's Python environment onto node-local disk (PREREG v1.2, W1).
#
#   rp_stage_env.sh --lock <rp_env.lock> --root <project root> --dest <new directory> [--report <file>]
#                   [--reserve-gb <G>]     (free space kept for the job's own caches on top; launcher: 8)
#   rp_stage_env.sh --archive <tar> --sha256 <hex> --python-version <x.y.z> --dest <dir> [--report <file>]
#                   (the second form is for cluster/rp_build_env.sh, which tests an archive before it has a lock)
#
# Why: gate RL retry 613968 (2026-11-30) spent 29 minutes importing its Python packages from the shared file
# system (/public: 85,568 files, 9,823 MiB; the trainer in D state at epc_proc_wait_request) and was killed at the
# 2,400 s start-up deadline before it had loaded its weights. Here the environment is read ONCE, as one archive,
# in one sequential stream, and every later import of the job (preflight, trainer, every Ray worker and vLLM
# process: they start sys.executable) reads node-local files.
#
# The archive (built by cluster/rp_build_env.sh) holds two trees, byte for byte as they were on /public:
#   python/   the uv-managed CPython the project venv was created from (cpython-3.12.13-linux-x86_64-gnu)
#   venv/     the project's .venv
# This script
#   1. refuses unless <dest> does not exist yet and its file system has the unpacked size + 2 GiB + the reserve free;
#   2. streams the archive once: tee into a FIFO read by sha256sum, and into `tar -x` under <dest>; the sha256 of
#      the stream must equal the pinned one (the lock, listed in rl/SHA256SUMS.rl and cluster/sbatch/rp_g0_SHA256SUMS),
#      else <dest> is removed;
#   3. points venv/bin/python at the staged interpreter (relative link ../../python/bin/python3.12) and rewrites the
#      `home` line of venv/pyvenv.cfg to <dest>/python/bin -- the only two places that named /public;
#   4. starts the staged interpreter with -I and requires: sys.prefix = <dest>/venv, sys.base_prefix = <dest>/python,
#      the pinned Python version, and torch, vllm, ray, verl, transformers and triton found under <dest>/venv
#      (importlib.util.find_spec: nothing is imported);
#   5. prints one line `RP_ENV_STAGED {json}` (and writes the json to --report): sizes, seconds, file system.
# It writes only <dest> and the work directory <dest>.stage/ next to it (the FIFO and the stream's sha256; removed
# on exit; a caller that removes <dest>* or its node scratch removes it too if this script was killed).
# Exit codes: 0 staged; 2 bad call or unreadable lock; 3 archive missing / unreadable / sha256 differs;
# 4 <dest> exists or not enough free space; 5 extraction failed; 6 the staged interpreter fails step 4.
# The caller runs this under `timeout` (rl/launch_rl.sh: rp_runlib.ENV_STAGE_TIMEOUT_S) and removes <dest> with its
# node scratch at the end of the job.
set -u
set -o pipefail

LOCK=""; ROOT=""; DEST=""; REPORT=""; ARCHIVE=""; WANT_SHA=""; PYVER=""; RESERVE_GB=0
while [ $# -gt 0 ]; do
  case "$1" in
    --lock|--root|--dest|--report|--archive|--sha256|--python-version|--reserve-gb)
      [ $# -ge 2 ] || { echo "RP_ENV_STAGE_REFUSED: $1 needs a value" >&2; exit 2; }
      case "$1" in
        --lock) LOCK=$2 ;; --root) ROOT=$2 ;; --dest) DEST=$2 ;; --report) REPORT=$2 ;;
        --archive) ARCHIVE=$2 ;; --sha256) WANT_SHA=$2 ;; --python-version) PYVER=$2 ;; --reserve-gb) RESERVE_GB=$2 ;;
      esac
      shift 2 ;;
    *) echo "RP_ENV_STAGE_REFUSED: unknown argument $1" >&2; exit 2 ;;
  esac
done
now() { date '+%Y-%m-%dT%H:%M:%S%z'; }
say() { echo "rp_stage_env $(now) $*"; }
die() { echo "RP_ENV_STAGE_REFUSED: $2" >&2; exit "$1"; }
sha_cmd() { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi; }

[ -n "$DEST" ] || die 2 "--dest is required"
case "$DEST" in /*) ;; *) die 2 "--dest must be an absolute path (got '$DEST')" ;; esac
DEST=${DEST%/}
UNPACKED=0
if [ -n "$LOCK" ]; then
  [ -z "$ARCHIVE$WANT_SHA$PYVER" ] || die 2 "--lock and --archive / --sha256 / --python-version exclude each other"
  [ -n "$ROOT" ] || die 2 "--lock needs --root"
  [ -r "$LOCK" ] || die 2 "cannot read the lock $LOCK"
  lockval() {   # the value of key $1; exactly one line `key=value` must exist
    local n v
    n=$(grep -c -E "^$1=" "$LOCK")
    [ "$n" = 1 ] || return 1
    v=$(grep -E "^$1=" "$LOCK" | cut -d= -f2-)
    printf '%s' "$v"
  }
  FORMAT=$(lockval format) || die 2 "the lock has no single format= line"
  [ "$FORMAT" = rp_env_lock_v1 ] || die 2 "unknown lock format '$FORMAT'"
  REL=$(lockval archive) || die 2 "the lock has no single archive= line"
  WANT_SHA=$(lockval sha256) || die 2 "the lock has no single sha256= line"
  PYVER=$(lockval python) || die 2 "the lock has no single python= line"
  UNPACKED=$(lockval unpacked_bytes) || die 2 "the lock has no single unpacked_bytes= line"
  BYTES=$(lockval bytes) || die 2 "the lock has no single bytes= line"
  case "$REL" in ''|/*|*..*) die 2 "archive= must be a path relative to the root without '..' (got '$REL')" ;; esac
  ARCHIVE="${ROOT%/}/$REL"
  [[ "$BYTES" =~ ^[0-9]+$ ]] || die 2 "bytes= is not a number"
else
  [ -n "$ARCHIVE" ] && [ -n "$WANT_SHA" ] && [ -n "$PYVER" ] || die 2 "give --lock and --root, or --archive, --sha256 and --python-version"
  BYTES=""
fi
[[ "$WANT_SHA" =~ ^[0-9a-f]{64}$ ]] || die 2 "the pinned sha256 is not 64 lower-case hex digits"
[[ "$PYVER" =~ ^3\.[0-9]+\.[0-9]+$ ]] || die 2 "the pinned Python version '$PYVER' is not x.y.z"
[[ "$UNPACKED" =~ ^[0-9]+$ ]] || die 2 "unpacked_bytes= is not a number"
[[ "$RESERVE_GB" =~ ^[0-9]+$ ]] || die 2 "--reserve-gb must be a whole number of GiB"
PYMM=${PYVER%.*}

# 1. the archive, the destination, the free space
[ -f "$ARCHIVE" ] && [ -r "$ARCHIVE" ] || die 3 "the environment archive $ARCHIVE is missing or unreadable"
HAVE_BYTES=$(stat -c %s "$ARCHIVE" 2>/dev/null || stat -f %z "$ARCHIVE")
if [ -n "$BYTES" ] && [ "$HAVE_BYTES" != "$BYTES" ]; then
  die 3 "the environment archive $ARCHIVE has $HAVE_BYTES bytes, the lock says $BYTES"
fi
[ "$UNPACKED" -gt 0 ] || UNPACKED=$HAVE_BYTES          # build mode: a tar is a little larger than its contents
[ -e "$DEST" ] && die 4 "the destination $DEST exists already"
[ -e "$DEST.stage" ] && die 4 "the work directory $DEST.stage exists already"
PARENT=$(dirname "$DEST")
mkdir -p "$PARENT" || die 4 "cannot create $PARENT"
FREE_KB=$(df -Pk "$PARENT" | awk 'NR == 2 {print $4}')
FSTYPE=$(df -PT "$PARENT" 2>/dev/null | awk 'NR == 2 {print $2}')
[[ "$FREE_KB" =~ ^[0-9]+$ ]] || die 4 "cannot read the free space of $PARENT"
NEED_KB=$(( UNPACKED / 1024 + (2 + RESERVE_GB) * 1024 * 1024 ))
[ "$FREE_KB" -ge "$NEED_KB" ] || die 4 "$PARENT has $FREE_KB KiB free, staging needs $NEED_KB KiB (unpacked size + 2 GiB + reserve $RESERVE_GB GiB)"
mkdir "$DEST" || die 4 "cannot create $DEST"
mkdir "$DEST.stage" || { rmdir "$DEST"; die 4 "cannot create $DEST.stage"; }
FIFO="$DEST.stage/fifo"
SHA_OUT="$DEST.stage/sha256"
SHA_PID=""
on_exit() {
  [ -n "$SHA_PID" ] && kill "$SHA_PID" 2>/dev/null
  rm -rf -- "$DEST.stage"
}
trap on_exit EXIT
fail() {   # fail <rc> <message>: nothing half-staged is left behind
  rm -rf -- "$DEST"
  die "$1" "$2"
}
say "staging $ARCHIVE ($HAVE_BYTES bytes, sha256 ${WANT_SHA:0:16}...) to $DEST on $(hostname) ($FSTYPE, $FREE_KB KiB free)"

# 2. one sequential read: sha256 of the stream and the extraction from the same bytes
rm -f -- "$FIFO" "$SHA_OUT"
mkfifo "$FIFO" || fail 4 "cannot create the FIFO $FIFO"
sha_cmd < "$FIFO" > "$SHA_OUT" &
SHA_PID=$!
T0=$(date +%s.%N)
tee "$FIFO" < "$ARCHIVE" | tar -x -f - -C "$DEST"
RCS=("${PIPESTATUS[@]}")
# a tee that never opened the FIFO (the archive could not be opened) leaves the reader blocked in open(): end it
[ "${RCS[0]}" = 0 ] || kill "$SHA_PID" 2>/dev/null
wait "$SHA_PID"; SHA_RC=$?
SHA_PID=""
T1=$(date +%s.%N)
GOT_SHA=$(cut -c1-64 < "$SHA_OUT" 2>/dev/null)
say "read and extracted in $(awk -v a="$T0" -v b="$T1" 'BEGIN {printf "%.1f", b - a}') s: tee rc=${RCS[0]} tar rc=${RCS[1]} sha256 rc=$SHA_RC"
# tee rc 141 = SIGPIPE: tar stopped reading before the end of the stream (an extraction failure, not a read failure)
case "${RCS[0]}" in
  0) ;;
  141) fail 5 "tar -x stopped before the end of the archive (tar rc=${RCS[1]}, tee rc=141)" ;;
  *) fail 3 "reading $ARCHIVE failed (tee rc=${RCS[0]})" ;;
esac
[ "$SHA_RC" = 0 ] && [[ "$GOT_SHA" =~ ^[0-9a-f]{64}$ ]] || fail 3 "the sha256 of the stream could not be computed (rc=$SHA_RC)"
[ "$GOT_SHA" = "$WANT_SHA" ] || fail 3 "the archive's sha256 is $GOT_SHA, pinned $WANT_SHA"
[ "${RCS[1]}" = 0 ] || fail 5 "tar -x failed (rc=${RCS[1]})"

# 3. the two places that named the shared file system
TOP=$(cd "$DEST" && LC_ALL=C ls -A | tr '\n' ' ')       # C collation: the same message on every node
[ "$TOP" = "python venv " ] || fail 5 "the archive must hold exactly python/ and venv/ at its top, holds: $TOP"
[ -x "$DEST/python/bin/python$PYMM" ] || fail 5 "no interpreter python/bin/python$PYMM in the archive"
[ -f "$DEST/venv/pyvenv.cfg" ] || fail 5 "no venv/pyvenv.cfg in the archive"
[ "$(grep -c -E '^home *=' "$DEST/venv/pyvenv.cfg")" = 1 ] || fail 5 "venv/pyvenv.cfg must hold exactly one home line"
ln -sfn "../../python/bin/python$PYMM" "$DEST/venv/bin/python" || fail 5 "cannot relink venv/bin/python"
{ grep -v -E '^home *=' "$DEST/venv/pyvenv.cfg"; echo "home = $DEST/python/bin"; } > "$DEST/venv/pyvenv.cfg.new" \
  && mv -f "$DEST/venv/pyvenv.cfg.new" "$DEST/venv/pyvenv.cfg" || fail 5 "cannot rewrite venv/pyvenv.cfg"

# 4. the staged interpreter finds itself and the packages on node-local disk (nothing is imported)
T2=$(date +%s.%N)
CHECK='import importlib.util, json, os, sys
dest, want = os.path.realpath(sys.argv[1]), sys.argv[2]
venv, base = os.path.join(dest, "venv"), os.path.join(dest, "python")
inside = lambda p, d: p is not None and (os.path.realpath(p) + os.sep).startswith(d + os.sep)
out = {"prefix": sys.prefix, "base_prefix": sys.base_prefix, "executable": sys.executable,
       "version": "%d.%d.%d" % sys.version_info[:3], "origins": {}}
bad = []
if os.path.realpath(sys.prefix) != venv: bad.append("sys.prefix is not the staged venv")
if os.path.realpath(sys.base_prefix) != base: bad.append("sys.base_prefix is not the staged interpreter")
if out["version"] != want: bad.append("Python %s, pinned %s" % (out["version"], want))
if not inside(os.__file__, base): bad.append("the standard library is not the staged one")
for m in ("torch", "vllm", "ray", "verl", "transformers", "triton"):
    s = importlib.util.find_spec(m)
    o = s.origin if s is not None else None
    out["origins"][m] = o
    if not inside(o, venv): bad.append(m + " is not found in the staged venv")
out["ok"], out["problems"] = not bad, bad
print(json.dumps(out, sort_keys=True))
sys.exit(0 if not bad else 1)'
VOUT=$(cd / && "$DEST/venv/bin/python" -I -c "$CHECK" "$DEST" "$PYVER" 2>&1); VRC=$?
T3=$(date +%s.%N)
say "staged interpreter check rc=$VRC in $(awk -v a="$T2" -v b="$T3" 'BEGIN {printf "%.1f", b - a}') s: $(printf '%s' "$VOUT" | tail -n 1 | cut -c1-600)"
[ "$VRC" = 0 ] || fail 6 "the staged interpreter does not run from $DEST (rc=$VRC)"

# 5. the record
USED_KB=$(du -sk "$DEST" 2>/dev/null | cut -f1)
J=$(printf '{"dest": "%s", "archive": "%s", "archive_bytes": %s, "sha256": "%s", "sha256_ok": true, "python": "%s", "python_exe": "%s", "host": "%s", "fs_type": "%s", "free_kb_before": %s, "staged_kb": %s, "seconds_read_extract": %s, "seconds_check": %s, "finished": "%s"}' \
  "$DEST" "$ARCHIVE" "$HAVE_BYTES" "$GOT_SHA" "$PYVER" "$DEST/venv/bin/python" "$(hostname)" "${FSTYPE:-unknown}" "$FREE_KB" \
  "${USED_KB:-0}" "$(awk -v a="$T0" -v b="$T1" 'BEGIN {printf "%.1f", b - a}')" "$(awk -v a="$T2" -v b="$T3" 'BEGIN {printf "%.1f", b - a}')" "$(now)")
if [ -n "$REPORT" ]; then printf '%s\n' "$J" > "$REPORT" || fail 6 "cannot write the report $REPORT"; fi
echo "RP_ENV_STAGED $J"
exit 0
