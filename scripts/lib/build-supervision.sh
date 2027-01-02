#!/usr/bin/env bash
# Source after release-common.sh. Callbacks run in the caller's shell context.
build_run_leg() (
  local leg="$1" command="$2" leg_pid=$BASHPID
  set +m
  # Keep completion separate from the worker's private EXIT/cleanup traps.
  # A forked child can receive TERM before exec resets its inherited trap.
  trap '
    status=$?
    if [[ "$BASHPID" == "$leg_pid" ]]; then
      printf "%s %s\n" "$leg" "$status" >&8
    fi
  ' EXIT
  trap 'echo "$leg terminated (TERM)" >&2; exit 143' TERM
  trap 'echo "$leg terminated (INT)" >&2; exit 130' INT
  trap 'echo "$leg terminated (HUP)" >&2; exit 129' HUP
  "$command"
)

build_supervise_extract_trap_cmd() {
  local dash="${1:-}"
  [[ "$dash" == "--" ]] && shift
  build_supervise_prev_exit_cmd="${1:-}"
}

build_supervise_cleanup() {
  local rc=$? pid callback
  build_cancel_active=1
  trap - EXIT
  trap '' INT TERM
  for pid in ${build_leg_pids[@]+"${build_leg_pids[@]}"}; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  for callback in ${build_leg_cancellations[@]+"${build_leg_cancellations[@]}"}; do
    # Reset TERM in the callback subshell (keeping INT ignored) so callers
    # using `timeout 30 ssh` without `-k` can still terminate a hung child.
    (trap - TERM; "$callback") || printf 'WARNING: %s cancellation failed; inspect %s\n' "$build_context" "$build_log_dir" >&2
  done
  # Stop descendants as well as leaders, allowing bounded time for EXIT traps.
  sleep 2
  for pid in ${build_leg_pids[@]+"${build_leg_pids[@]}"}; do
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  exec 8>&-
  rm -f "$build_log_dir/completions"
  if [[ -n "${build_supervise_prev_exit_cmd:-}" ]]; then
    set +e
    (exit "$rc")
    eval "$build_supervise_prev_exit_cmd"
    set -e
  fi
  exit "$rc"
}

# context, log directory, sequential (0/1), then each leg's name, command,
# cancellation callback and log filename. Omit the second leg for single-role runs.
build_supervise() {
  local build_context="$1" build_log_dir="$2" sequential="$3"
  local first="$4" first_command="$5" first_cancel="$6" first_log="$7"
  local second="${8:-}" second_command="${9:-}" second_cancel="${10:-}" second_log="${11:-}"
  local completed status pid idx remaining=0 first_pid="" second_pid=""
  local build_cancel_active=0
  local -a build_leg_pids=() build_leg_cancellations=() active_pids=() active_cancellations=()
  local on_tick="${BUILD_SUPERVISE_ON_TICK:-}"
  local on_complete="${BUILD_SUPERVISE_ON_COMPLETE:-}"
  local prev_exit_trap="" prev_int_trap="" prev_term_trap="" build_supervise_prev_exit_cmd=""
  # In a Bash subshell, `trap -p` still prints the parent shell's traps even
  # though Bash cleared them for the subshell. Only save/chain/restore caller
  # traps in the root shell (`BASHPID == $$`).
  if [[ "$BASHPID" == "$$" ]]; then
    prev_exit_trap="$(trap -p EXIT)"
    prev_int_trap="$(trap -p INT)"
    prev_term_trap="$(trap -p TERM)"
    if [[ -n "$prev_exit_trap" ]]; then
      eval "build_supervise_extract_trap_cmd ${prev_exit_trap#trap }"
    fi
  fi
  mkdir -p "$build_log_dir"
  printf '[%s] log: %s/%s\n' "$first" "$build_log_dir" "$first_log"
  [[ -z "$second" ]] || printf '[%s] log: %s/%s\n' "$second" "$build_log_dir" "$second_log"
  mkfifo "$build_log_dir/completions"
  exec 8<>"$build_log_dir/completions"
  trap build_supervise_cleanup EXIT
  trap 'build_cancel_active=1; echo "$build_context interrupted (INT); stopping both legs" >&2; exit 130' INT
  trap 'build_cancel_active=1; echo "$build_context interrupted (TERM); stopping both legs" >&2; exit 143' TERM
  # Workers have private process groups. The foreground supervisor observes either
  # completion immediately, rather than blocking on the primary leg's build.
  set -m
  if [[ "$sequential" == 0 && -n "$second" ]]; then
    build_run_leg "$second" "$second_command" >"$build_log_dir/$second_log" 2>&1 &
    second_pid=$!
    build_leg_pids+=("$second_pid")
    build_leg_cancellations+=("$second_cancel")
    remaining=1
  fi
  build_run_leg "$first" "$first_command" >"$build_log_dir/$first_log" 2>&1 &
  first_pid=$!
  build_leg_pids+=("$first_pid")
  build_leg_cancellations+=("$first_cancel")
  remaining=$((remaining + 1))
  set +m
  while ((remaining)); do
    if (( build_cancel_active == 0 )) && [[ -n "$on_tick" ]]; then
      "$on_tick"
    fi
    # Poll with read -t 0, which consumes nothing. A timed read that expires
    # mid-line keeps its partial input, so the next read saw "xpert" for "expert".
    # Each leg writes its whole line in one printf, so a ready line is complete.
    if read -r -t 0 <&8; then
      read -r completed status <&8
    else
      # SIGKILL/OOM skips EXIT notification. Do not wait forever on a FIFO whose
      # write end the supervisor itself holds open; reap a dead worker instead.
      completed=""
      for pid in "${build_leg_pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
          [[ "$pid" != "$first_pid" ]] && completed="$second" || completed="$first"
          break
        fi
      done
      [[ -n "$completed" ]] || { sleep 1; continue; }
      # The poll above can run an instant before a worker's notification becomes
      # visible, and the notice is written before the worker exits: nothing writes
      # after exit, so give a dead worker's line a moment to surface before
      # misreporting a normal completion as a kill. A killed worker never writes,
      # so this read just times out before the diagnosis.
      if read -r -t 1 late_leg late_status <&8; then
        completed="$late_leg"
        status="$late_status"
      else
        status=0
        wait "$pid" || status=$?
        build_cancel_active=1
        release_die "[$completed] $build_context leg failed (exit $status); killed without exit status notification; stopping the other leg; see $build_log_dir"
      fi
    fi
    case "$completed" in
      "$first") pid="$first_pid" ;;
      "$second") pid="$second_pid" ;;
      *) build_cancel_active=1; release_die "invalid build leg completion: $completed" ;;
    esac
    wait "$pid" || true
    if [[ "$status" != 0 ]]; then
      build_cancel_active=1
      if [[ "$completed" == "$first" ]]; then
        tail -n 20 "$build_log_dir/$first_log" >&2
      else
        tail -n 20 "$build_log_dir/$second_log" >&2
      fi
      release_die "[$completed] $build_context leg failed (exit $status); stopping the other leg; see $build_log_dir"
    fi
    # Do not retain completed group IDs or their cancellation callbacks: another
    # job could later reuse the PID, or a released remote host could be reassigned.
    active_pids=()
    active_cancellations=()
    for idx in "${!build_leg_pids[@]}"; do
      if [[ "${build_leg_pids[$idx]}" != "$pid" ]]; then
        active_pids+=("${build_leg_pids[$idx]}")
        active_cancellations+=("${build_leg_cancellations[$idx]}")
      fi
    done
    build_leg_pids=("${active_pids[@]+"${active_pids[@]}"}")
    build_leg_cancellations=("${active_cancellations[@]+"${active_cancellations[@]}"}")
    printf '[%s] %s leg complete\n' "$completed" "$build_context"
    if (( build_cancel_active == 0 )) && [[ -n "$on_complete" ]]; then
      "$on_complete" "$completed" "$status" || {
        build_cancel_active=1
        release_die "[$completed] $build_context post-completion hook failed; stopping remaining leg; see $build_log_dir"
      }
    fi
    remaining=$((remaining - 1))
    if [[ "$sequential" == 1 && "$completed" == "$first" && -n "$second" ]]; then
      set -m
      build_run_leg "$second" "$second_command" >"$build_log_dir/$second_log" 2>&1 &
      second_pid=$!
      build_leg_pids+=("$second_pid")
      build_leg_cancellations+=("$second_cancel")
      remaining=$((remaining + 1))
      set +m
    fi
  done
  if [[ -n "$prev_exit_trap" ]]; then eval "$prev_exit_trap"; else trap - EXIT; fi
  if [[ -n "$prev_int_trap" ]]; then eval "$prev_int_trap"; else trap - INT; fi
  if [[ -n "$prev_term_trap" ]]; then eval "$prev_term_trap"; else trap - TERM; fi
  exec 8>&-
  rm -f "$build_log_dir/completions"
}
